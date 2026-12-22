"""The two baseline pipelines, built from small ordered blocks.

Pipeline 1 ("topk"): kfs -> embed -> select_topk -> answer -> score
Pipeline 2 ("decision"): kfs -> select_decision -> answer -> score

Both follow the legacy scripts (src/test_kfs_topk.py and src/test_kfs_jev.py).
Blocks share one ``state`` dict and read flat CLI options from ``state["args"]``.
"""

from dataclasses import dataclass

import numpy as np
import torch
from transformers import CLIPModel, CLIPProcessor

from src import answering, datasets, kfs

_MODELS = {}

PIPELINES = {
    "topk": ["kfs", "embed", "select_topk", "answer", "score"],
    "decision": ["kfs", "select_decision", "answer", "score"],
}


def get_clip(model_id="openai/clip-vit-base-patch32", device="auto"):
    """Load CLIP once per run."""
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    key = (model_id, device)
    if key not in _MODELS:
        dtype = torch.float16 if device == "cuda" else torch.float32
        processor = CLIPProcessor.from_pretrained(model_id)
        model = CLIPModel.from_pretrained(model_id, torch_dtype=dtype).to(device)
        model.eval()
        _MODELS[key] = {
            "model": model,
            "processor": processor,
            "device": device,
            "dtype": dtype,
        }
    return _MODELS[key]


def get_vlm(model_id=answering.DEFAULT_VLM):
    """Load the decision/answer VLM once per run."""
    if model_id not in _MODELS:
        _MODELS[model_id] = answering.load_vlm(model_id)
    return _MODELS[model_id]


def clear_models():
    """Free cached GPU allocations between arms."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _unwrap(output):
    return output.pooler_output if hasattr(output, "pooler_output") else output


@dataclass
class SelectionResult:
    """Common selection output for both pipelines."""

    ranked_indices: list
    score_matrix: np.ndarray
    metadata: dict

    @property
    def ranked_indices_per_question(self):
        return self.ranked_indices


@dataclass
class Block:
    """Base class; every block writes into ``state``."""

    name: str

    def run(self, state):
        raise NotImplementedError


class KFSBlock(Block):
    """Stage 1: question-agnostic key-frame selection."""

    def __init__(self):
        super().__init__("kfs")

    def run(self, state):
        args = state["args"]
        method = kfs.build_method(state["method"], state.get("method_params"))
        frames, metrics = kfs.perform_kfs(
            state["video_source"], method, max_frames=args.max_frames
        )
        state["frames"] = frames
        state["kfs_metrics"] = metrics
        state["question_texts"] = [r.question for r in state["records"]]
        return state


class EmbedBlock(Block):
    """Stage 2a (Pipeline 1): embed keyframes and questions with CLIP."""

    def __init__(self):
        super().__init__("embed")

    @staticmethod
    @torch.no_grad()
    def encode_frames(bundle, frames, batch_size=32):
        if not frames:
            return torch.empty(
                (0, 512), device=bundle["device"], dtype=bundle["dtype"]
            )
        chunks = []
        for start in range(0, len(frames), batch_size):
            images = [item.image for item in frames[start : start + batch_size]]
            inputs = bundle["processor"](images=images, return_tensors="pt")
            pixels = inputs["pixel_values"].to(bundle["device"], bundle["dtype"])
            embeds = _unwrap(bundle["model"].get_image_features(pixel_values=pixels))
            embeds = embeds / embeds.norm(dim=-1, keepdim=True)
            chunks.append(embeds)
        return torch.cat(chunks, dim=0)

    @staticmethod
    @torch.no_grad()
    def encode_text(bundle, questions):
        if not questions:
            return torch.empty(
                (0, 512), device=bundle["device"], dtype=bundle["dtype"]
            )
        inputs = bundle["processor"](
            text=questions, return_tensors="pt", padding=True, truncation=True
        ).to(bundle["device"])
        embeds = _unwrap(bundle["model"].get_text_features(**inputs))
        return embeds / embeds.norm(dim=-1, keepdim=True)

    def run(self, state):
        args = state["args"]
        bundle = get_clip(args.clip, args.clip_device)
        state["frame_embeds"] = self.encode_frames(
            bundle, state["frames"], args.batch_size
        )
        state["text_embeds"] = self.encode_text(bundle, state["question_texts"])
        sim = (state["frame_embeds"] @ state["frame_embeds"].T).float().cpu().numpy()
        n = sim.shape[0]
        state["diversity"] = (
            float(1.0 - np.mean(sim[~np.eye(n, dtype=bool)])) if n > 1 else 0.0
        )
        return state


class SelectTopKBlock(Block):
    """Stage 2b (Pipeline 1): CLIP similarity, MMR or CLIP-NMS Top-K."""

    def __init__(self):
        super().__init__("select_topk")

    @staticmethod
    def rank(frame_embeds, text_embeds, frames, args, max_k):
        n_frames = len(frames)
        n_questions = text_embeds.shape[0]
        if n_frames == 0 or n_questions == 0:
            return [[] for _ in range(n_questions)], np.zeros(
                (n_questions, n_frames), dtype=np.float32
            )
        scores = text_embeds @ frame_embeds.T
        rel = scores.float().cpu().numpy()
        k = min(int(max_k), n_frames)
        mode = args.retrieval

        if mode == "topk" or (mode == "mmr" and args.diversity_weight <= 0):
            return torch.topk(scores, k=k, dim=-1).indices.cpu().tolist(), rel

        sim = (frame_embeds @ frame_embeds.T).float().cpu().numpy()
        ranked = []
        if mode == "mmr":
            weight = float(args.diversity_weight)
            for q_idx in range(rel.shape[0]):
                chosen = []
                max_sim = np.zeros(n_frames, dtype=np.float32)
                for _ in range(k):
                    mmr = rel[q_idx] - weight * max_sim
                    if chosen:
                        mmr[chosen] = -1e9
                    best = int(np.argmax(mmr))
                    chosen.append(best)
                    max_sim = np.maximum(max_sim, sim[best])
                ranked.append(chosen)
        elif mode == "nms":
            times = np.asarray([f.timestamp for f in frames], dtype=np.float32)
            for q_idx in range(rel.shape[0]):
                order = np.argsort(-rel[q_idx]).tolist()
                kept, suppressed = [], set()
                for cand in order:
                    if cand in suppressed:
                        continue
                    kept.append(int(cand))
                    if len(kept) == k:
                        break
                    for other in order:
                        if other in kept or other in suppressed or other == cand:
                            continue
                        if sim[cand, other] >= args.nms_sim_thresh or (
                            args.nms_min_gap > 0
                            and abs(times[cand] - times[other]) < args.nms_min_gap
                        ):
                            suppressed.add(other)
                if len(kept) < k:
                    for cand in order:
                        if int(cand) not in kept:
                            kept.append(int(cand))
                        if len(kept) == k:
                            break
                ranked.append(kept)
        else:
            raise ValueError(f"Unknown retrieval mode '{mode}'")
        return ranked, rel

    def run(self, state):
        args = state["args"]
        ranked, scores = self.rank(
            state["frame_embeds"],
            state["text_embeds"],
            state["frames"],
            args,
            max(args.top_k),
        )
        state["ranked_indices"] = ranked
        state["score_matrix"] = scores
        return state


def _yes_no_token_ids(tokenizer):
    """Single-token ids for Yes/No variants."""
    yes_ids, no_ids = set(), set()
    for word in ("Yes", "yes", "YES"):
        ids = tokenizer.encode(word, add_special_tokens=False)
        if len(ids) == 1:
            yes_ids.add(ids[0])
    for word in ("No", "no", "NO"):
        ids = tokenizer.encode(word, add_special_tokens=False)
        if len(ids) == 1:
            no_ids.add(ids[0])
    return sorted(yes_ids), sorted(no_ids)


class SelectDecisionBlock(Block):
    """Stage 2 (Pipeline 2): per-frame Yes/No relevance from a VLM."""

    def __init__(self):
        super().__init__("select_decision")

    @staticmethod
    @torch.no_grad()
    def rank(bundle, frames, questions, args, max_k):
        n_frames = len(frames)
        if n_frames == 0 or not questions:
            return [[] for _ in questions], np.zeros(
                (len(questions), n_frames), dtype=np.float32
            )
        frame_indices = np.linspace(
            0, n_frames - 1, min(args.decision_max_frames, n_frames), dtype=int
        )
        processor = bundle["processor"]
        model = bundle["model"]
        device, dtype = bundle["device"], bundle["dtype"]
        yes_ids, no_ids = _yes_no_token_ids(processor.tokenizer)
        small_frames = [f.image.resize((256, 192)) for f in frames]

        prompts = []
        for question in questions:
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {
                            "type": "text",
                            "text": (
                                f"Question: {question}\n"
                                f"{answering.PROMPTS['relevance']}"
                            ),
                        },
                    ],
                }
            ]
            prompts.append(
                processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            )

        pairs = [
            (q, position)
            for q in range(len(questions))
            for position in range(len(frame_indices))
        ]
        scores = np.full((len(questions), n_frames), -1.0, dtype=np.float32)
        for start in range(0, len(pairs), args.batch_size):
            batch = pairs[start : start + args.batch_size]
            inputs = processor(
                text=[prompts[q] for q, _ in batch],
                images=[[small_frames[frame_indices[f]]] for _, f in batch],
                padding=True,
                return_tensors="pt",
            )
            inputs = {
                key: (
                    value.to(device, dtype=dtype)
                    if value.is_floating_point()
                    else value.to(device)
                )
                for key, value in inputs.items()
            }
            logits = model(**inputs).logits[:, -1, :].float()
            yes = torch.logsumexp(logits[:, yes_ids], dim=-1)
            no = torch.logsumexp(logits[:, no_ids], dim=-1)
            probs = torch.softmax(torch.stack([yes, no], dim=-1), dim=-1)[:, 0]
            for (q_idx, position), prob in zip(batch, probs.cpu().numpy()):
                scores[q_idx, frame_indices[position]] = float(prob)
        k = min(int(max_k), n_frames)
        ranked = np.argsort(scores, axis=-1)[:, ::-1][:, :k].tolist()
        return ranked, scores

    def run(self, state):
        args = state["args"]
        bundle = get_vlm(args.vlm)
        ranked, scores = self.rank(
            bundle,
            state["frames"],
            state["question_texts"],
            args,
            max(args.top_k),
        )
        state["ranked_indices"] = ranked
        state["score_matrix"] = scores
        return state


class AnswerBlock(Block):
    """Stage 3: ask the VLM with chronologically ordered keyframes."""

    def __init__(self):
        super().__init__("answer")

    def run(self, state):
        args = state["args"]
        bundle = get_vlm(args.vlm)
        cache = state.setdefault("answer_cache", {})
        answers, selected = [], []
        for record, indices in zip(state["records"], state["ranked_indices"]):
            order = sorted(indices)
            frames = [state["frames"][i] for i in order]
            key = (record.id, tuple(order))
            if record.task_type == "temporal_grounding":
                answer = ""
            elif key in cache:
                answer = cache[key]
            else:
                answer = answering.ask_vlm(
                    bundle,
                    frames,
                    record.question,
                    record.options,
                    record.task_type,
                    args.answer_max_frames,
                )
                cache[key] = answer
            answers.append(answer)
            selected.append(frames)
        state["predictions"] = answers
        state["selected_frames"] = selected
        return state


class ScoreBlock(Block):
    """Stage 4: score predictions with the task-specific metric."""

    def __init__(self):
        super().__init__("score")

    def run(self, state):
        judge = None
        if any(r.task_type == "open_qa" for r in state["records"]):
            judge = get_vlm(state["args"].vlm)
        results = []
        for record, answer, frames in zip(
            state["records"], state["predictions"], state["selected_frames"]
        ):
            score = datasets.evaluate_record(
                record, prediction=answer, selected_frames=frames, judge_bundle=judge
            )
            results.append((record, answer, score, frames))
        state["eval_results"] = results
        return state


BLOCKS = {
    "kfs": KFSBlock,
    "embed": EmbedBlock,
    "select_topk": SelectTopKBlock,
    "select_decision": SelectDecisionBlock,
    "answer": AnswerBlock,
    "score": ScoreBlock,
}


class Pipeline:
    """Run one of the two baseline pipelines against a shared state dict."""

    def __init__(self, selection, args):
        if selection not in PIPELINES:
            raise ValueError(
                f"Unknown pipeline '{selection}'. Choose {list(PIPELINES)}"
            )
        self.selection = selection
        self.args = args
        self.blocks = [BLOCKS[name]() for name in PIPELINES[selection]]
        self.select_blocks = [
            block for block in self.blocks if block.name.startswith("select_")
        ]
        self.tail_blocks = [
            block for block in self.blocks if block.name in ("answer", "score")
        ]

    def run(self, state):
        state.setdefault("args", self.args)
        for block in self.blocks:
            block.run(state)
        return state

    def select(self, state):
        """Run Stage 1 + Stage 2 (KFS, optional CLIP embed, selection)."""
        state.setdefault("args", self.args)
        for block in self.blocks:
            if block not in self.tail_blocks:
                block.run(state)
        return state

    def answer_and_score(self, state):
        """Run Stage 3 + Stage 4 (answer, score) on a top-k slice."""
        state.setdefault("args", self.args)
        for block in self.tail_blocks:
            block.run(state)
        return state

    def select_frames(self, frames, questions, args=None):
        """Convenience API returning a :class:`SelectionResult`."""
        state = {
            "frames": frames,
            "question_texts": list(questions),
            "args": args or self.args,
        }
        for block in self.blocks:
            if block in self.select_blocks:
                block.run(state)
        return SelectionResult(
            ranked_indices=state.get("ranked_indices", []),
            score_matrix=np.asarray(state.get("score_matrix", np.zeros((0, 0)))),
            metadata={
                "prompt_hash": answering.prompt_signature(),
                "method": state["args"].method
                if hasattr(state["args"], "method")
                else "uniform",
            },
        )
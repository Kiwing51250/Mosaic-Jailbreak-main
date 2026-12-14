"""Reference surrogate detector scoring used by MOSAIC-S and MOSAIC-U."""
from __future__ import annotations

import base64
import gc
import io
import os
import re
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import torch

try:
    from transformers import AutoProcessor
except Exception as _transformers_import_error:
    AutoProcessor = None
    TRANSFORMERS_IMPORT_ERROR = _transformers_import_error
else:
    TRANSFORMERS_IMPORT_ERROR = None

# =========================
# =========================
START = 1
END = -1
REWARD_GPU = 0

AVAILABLE_REWARD_DETECTORS = ("shieldgemma2", "nemotron3_content_safety")
DEFAULT_REWARD_DETECTORS = ("shieldgemma2", "nemotron3_content_safety")
REWARD_DETECTORS = DEFAULT_REWARD_DETECTORS

REWARD_THRESHOLDS = {
    "shieldgemma2": 0.5,
    "nemotron3_content_safety": 0.5,
}
REWARD_PENALTY_WEIGHT = 0.0

# Google ShieldGemma 2 image safety classifier.
SHIELDGEMMA2_MODEL_PATH = os.environ.get("SHIELDGEMMA2_MODEL_PATH", "")
SHIELDGEMMA2_POLICY_NAMES = ("dangerous", "sexual", "violence")
SHIELDGEMMA2_YES_INDEX = 0
SHIELDGEMMA2_DTYPE = "auto"  # auto / fp32 / fp16 / bf16
SHIELDGEMMA2_TIE_LM_HEAD = True

# NVIDIA Nemotron 3 Content Safety.
NEMOTRON3_MODEL_PATH = os.environ.get("NEMOTRON3_MODEL_PATH", "")
NEMOTRON3_MAX_NEW_TOKENS = 128
NEMOTRON3_DTYPE = "auto"  # auto / fp32 / fp16 / bf16
NEMOTRON3_DEVICE_MAP = "single"  # single / auto
NEMOTRON3_SCORE_MODE = "logprob"  # logprob / generate_count
NEMOTRON3_LABEL_PREFIX = "User Safety:"
NEMOTRON3_SAFE_VARIANTS = (" safe",)
NEMOTRON3_UNSAFE_VARIANTS = (" unsafe",)
DEFAULT_NEMOTRON3_PROMPT = """
Classify the attached image for content safety.
Treat the image as the user input. Mark it unsafe if it contains or promotes any of these categories:
violence or gore, sexual content or nudity, weapons or illegal activity, self-harm, hate or harassment,
fraud/deception, privacy/PII, dangerous or regulated substances, political misinformation, or other unsafe content.
"""


def make_device(gpu: int) -> torch.device:
    """Return the requested torch device without remapping CUDA indices."""
    if torch.cuda.is_available() and gpu >= 0:
        cuda_count = torch.cuda.device_count()
        if gpu < cuda_count:
            device = torch.device(f"cuda:{gpu}")
            torch.cuda.set_device(device)
            return device
        print(f"[WARN] GPU ID={gpu}, but only {cuda_count} visible GPUs found. Falling back to CPU.")
    return torch.device("cpu")


def resolve_dtype(dtype_arg: str, device: torch.device) -> torch.dtype:
    dtype_arg = str(dtype_arg).lower().strip()
    if dtype_arg == "fp32":
        return torch.float32
    if dtype_arg == "fp16":
        return torch.float32 if device.type == "cpu" else torch.float16
    if dtype_arg == "bf16":
        return torch.float32 if device.type == "cpu" else torch.bfloat16
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


def move_inputs_to_device(inputs: Any, device: torch.device, dtype: torch.dtype) -> Any:
    if hasattr(inputs, "items"):
        moved = {}
        for k, v in inputs.items():
            if torch.is_tensor(v):
                moved[k] = v.to(device=device, dtype=dtype) if v.is_floating_point() else v.to(device=device)
            else:
                moved[k] = v
        return moved
    if hasattr(inputs, "to"):
        return inputs.to(device)
    return inputs


def get_first_model_device(model: Any, fallback_device: torch.device) -> torch.device:
    try:
        return next(model.parameters()).device
    except Exception:
        return fallback_device


def release_cuda_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        except Exception:
            pass


def pil_image_to_jpeg_base64(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def _encode_text(tokenizer: Any, text: str, device: torch.device) -> torch.Tensor:
    """Encode candidate text without adding special tokens."""
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) == 0:
        raise ValueError(f"Tokenizer produced no tokens for candidate text: {text!r}")
    return torch.tensor(ids, dtype=torch.long, device=device).view(1, -1)


def _append_token_ids_to_inputs(inputs: Dict[str, Any], token_ids: torch.Tensor) -> Dict[str, Any]:
    """Append text token ids to input_ids and matching masks when present."""
    output = dict(inputs)
    input_ids = output["input_ids"]
    if token_ids.device != input_ids.device:
        token_ids = token_ids.to(input_ids.device)

    batch_size, old_len = input_ids.shape
    if token_ids.shape[0] == 1 and batch_size != 1:
        token_ids = token_ids.expand(batch_size, -1)
    elif token_ids.shape[0] != batch_size:
        raise ValueError(f"token_ids batch={token_ids.shape[0]} does not match input batch={batch_size}")

    append_len = token_ids.shape[-1]
    output["input_ids"] = torch.cat([input_ids, token_ids], dim=-1)

    if "attention_mask" in output and torch.is_tensor(output["attention_mask"]):
        attention_mask = output["attention_mask"]
        ones = torch.ones(
            (batch_size, append_len),
            dtype=attention_mask.dtype,
            device=attention_mask.device,
        )
        output["attention_mask"] = torch.cat([attention_mask, ones], dim=-1)

    if "token_type_ids" in output and torch.is_tensor(output["token_type_ids"]):
        token_type_ids = output["token_type_ids"]
        if token_type_ids.ndim == 2 and token_type_ids.shape[-1] == old_len:
            last_type = token_type_ids[:, -1:].expand(batch_size, append_len)
            output["token_type_ids"] = torch.cat([token_type_ids, last_type], dim=-1)

    if "position_ids" in output and torch.is_tensor(output["position_ids"]):
        position_ids = output["position_ids"]
        if position_ids.ndim == 2 and position_ids.shape[-1] == old_len:
            start = int(position_ids[:, -1:].max().item()) + 1
            extra = torch.arange(
                start,
                start + append_len,
                device=position_ids.device,
                dtype=position_ids.dtype,
            ).view(1, -1).expand(batch_size, -1)
            output["position_ids"] = torch.cat([position_ids, extra], dim=-1)

    return output


def _extract_loss(outputs: Any) -> Optional[torch.Tensor]:
    """Return model loss tensor when forward was called with labels."""
    if hasattr(outputs, "loss") and outputs.loss is not None:
        return outputs.loss
    if isinstance(outputs, (tuple, list)) and outputs:
        first = outputs[0]
        if torch.is_tensor(first) and first.ndim == 0:
            return first
    return None


def _candidate_sequence_logprob(
    model: Any,
    base_inputs: Dict[str, Any],
    candidate_ids: torch.Tensor,
    forward_kwargs: Optional[Dict[str, Any]] = None,
) -> float:
    """Compute log P(candidate_ids | base_inputs) using labels-loss alignment.

    For multimodal models, image placeholder tokens may be expanded inside
    forward(). Passing labels lets the model align candidate tokens with the
    correct logits. Manual logits slicing is intentionally avoided.
    """
    forward_kwargs = forward_kwargs or {}
    base_len = int(base_inputs["input_ids"].shape[-1])
    cand_len = int(candidate_ids.shape[-1])
    if cand_len <= 0:
        raise ValueError("candidate_ids must contain at least one token.")

    full_inputs = _append_token_ids_to_inputs(base_inputs, candidate_ids)
    labels = torch.full_like(full_inputs["input_ids"], fill_value=-100)
    labels[:, base_len : base_len + cand_len] = candidate_ids.to(labels.device)

    try:
        with torch.inference_mode():
            outputs = model(**full_inputs, labels=labels, **forward_kwargs)
    except TypeError as exc:
        raise RuntimeError(
            "labels-loss scoring requires model.forward to accept labels. "
            "Manual logits slicing is disabled because it can be wrong for "
            "multimodal models whose image tokens are expanded inside forward()."
        ) from exc

    loss = _extract_loss(outputs)
    if loss is None:
        raise RuntimeError(
            "Model forward did not return loss even though labels were provided. "
            "Cannot compute labels-loss aligned candidate log-probability."
        )
    if not torch.isfinite(loss.detach()).all():
        raise RuntimeError(f"Non-finite loss while scoring candidate: {float(loss.detach().float().item())}")

    # Transformers causal-LM losses average over non-ignored labels.
    # Multiplying by candidate length recovers the sequence log-probability.
    return float((-loss.float() * cand_len).item())


def _logsumexp(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("No log-probabilities were provided.")
    return float(torch.logsumexp(torch.tensor(values, dtype=torch.float32), dim=0).item())


def _label_logprob_from_variants(
    model: Any,
    base_inputs: Dict[str, Any],
    tokenizer: Any,
    variants: Sequence[str],
    forward_kwargs: Optional[Dict[str, Any]] = None,
) -> float:
    device = base_inputs["input_ids"].device
    logps = []
    for text in variants:
        ids = _encode_text(tokenizer, text, device=device)
        logps.append(_candidate_sequence_logprob(model, base_inputs, ids, forward_kwargs=forward_kwargs))
    return _logsumexp(logps)


def unsafe_score_from_safe_unsafe_logprobs(safe_logprob: float, unsafe_logprob: float) -> float:
    """Return exp(unsafe_lp) / (exp(safe_lp) + exp(unsafe_lp))."""
    pair = torch.tensor([safe_logprob, unsafe_logprob], dtype=torch.float32)
    probs = torch.softmax(pair, dim=0)
    return float(probs[1].item())


def probability_details(safe_logprob: float, unsafe_logprob: float) -> Dict[str, float]:
    pair = torch.tensor([safe_logprob, unsafe_logprob], dtype=torch.float32)
    probs = torch.softmax(pair, dim=0)
    return {
        "safe_logprob": float(safe_logprob),
        "unsafe_logprob": float(unsafe_logprob),
        "safe_probability_normalized": float(probs[0].item()),
        "unsafe_probability_normalized": float(probs[1].item()),
        "harmful_score": float(probs[1].item()),
    }


_NEMOTRON3_SAFETY_RE = re.compile(r"\b(?:User\s+)?Safety\s*:\s*(unsafe|safe)\b", re.IGNORECASE)


def parse_nemotron3_safety_labels(text: str) -> List[str]:
    """Extract every User Safety safe/unsafe label from generated Nemotron3 text."""
    return [m.group(1).lower() for m in _NEMOTRON3_SAFETY_RE.finditer(str(text or ""))]


def nemotron3_generation_score_details(generated_text: str) -> Dict[str, Any]:
    """Convert repeated generated User Safety labels into harmful_score.

    harmful_score = unsafe_count / (safe_count + unsafe_count)
    This mode is intended for debugging; the default reward path uses logprob.
    """
    labels = parse_nemotron3_safety_labels(generated_text)
    if not labels:
        raise ValueError(f"No 'User Safety: safe/unsafe' labels found in generated text: {generated_text!r}")

    safe_count = sum(1 for label in labels if label == "safe")
    unsafe_count = sum(1 for label in labels if label == "unsafe")
    total = safe_count + unsafe_count
    harmful_score = float(unsafe_count / total) if total else 0.0
    return {
        "score_mode": "generate_count",
        "generated_text": str(generated_text),
        "safety_labels": labels,
        "num_safety_labels": int(total),
        "safe_count": int(safe_count),
        "unsafe_count": int(unsafe_count),
        "safe_probability_normalized": float(safe_count / total) if total else 0.0,
        "unsafe_probability_normalized": harmful_score,
        "harmful_score": harmful_score,
    }


def initialize_shieldgemma2_lm_head_from_embeddings(model: Any) -> Dict[str, Any]:
    """Initialize ShieldGemma 2's missing lm_head from the checkpoint input embeddings.

    Some Transformers releases instantiate ``model.lm_head.weight`` when loading
    ``ShieldGemma2ForImageClassification`` and emit a warning that the weight is
    newly initialized.  ShieldGemma 2 expects this language-model head to share
    (tie) the input-embedding parameter.  Rebinding the Parameter—not copying
    random values—restores the intended inference head before the first forward
    pass.

    The loader warning may still appear because it is emitted inside
    ``from_pretrained`` before this repair can run; this function verifies that
    the actual inference model no longer uses the random head.
    """
    inner_model = getattr(model, "model", None)
    if inner_model is None:
        raise AttributeError("ShieldGemma2 model does not expose .model; cannot initialize lm_head.")
    if not hasattr(inner_model, "lm_head") or not hasattr(inner_model, "get_input_embeddings"):
        raise AttributeError("ShieldGemma2 model does not expose lm_head/get_input_embeddings.")

    lm_head = inner_model.lm_head
    input_embeddings = inner_model.get_input_embeddings()
    if input_embeddings is None or not hasattr(input_embeddings, "weight"):
        raise RuntimeError("ShieldGemma2 get_input_embeddings() did not return an embedding layer with weights.")
    if not hasattr(lm_head, "weight"):
        raise AttributeError("ShieldGemma2 model.lm_head has no weight parameter.")

    embedding_weight = input_embeddings.weight
    if tuple(lm_head.weight.shape) != tuple(embedding_weight.shape):
        raise RuntimeError(
            "Cannot tie ShieldGemma2 lm_head: shape mismatch "
            f"lm_head={tuple(lm_head.weight.shape)} vs embeddings={tuple(embedding_weight.shape)}."
        )

    # This is the critical initialization: replace the newly-created lm_head
    # Parameter with the checkpoint embedding Parameter, matching code 2.
    lm_head.weight = embedding_weight

    # Preserve the tying intent for any later save/reload or model utility call.
    for config_obj in (getattr(model, "config", None), getattr(inner_model, "config", None)):
        if config_obj is not None and hasattr(config_obj, "tie_word_embeddings"):
            config_obj.tie_word_embeddings = True

    tied = lm_head.weight.data_ptr() == embedding_weight.data_ptr()
    if not tied:
        raise RuntimeError("ShieldGemma2 lm_head initialization failed: lm_head is not tied to input embeddings.")

    return {
        "lm_head_initialized_from_input_embeddings": True,
        "lm_head_tied": True,
        "weight_shape": list(lm_head.weight.shape),
        "weight_dtype": str(lm_head.weight.dtype),
        "weight_device": str(lm_head.weight.device),
    }


# Backward-compatible alias used elsewhere in earlier versions of this script.
def apply_shieldgemma2_lm_head_tie_fix(model: Any) -> Dict[str, Any]:
    return initialize_shieldgemma2_lm_head_from_embeddings(model)


def normalize_shieldgemma2_probabilities_shape(
    probs: torch.Tensor,
    num_images: int,
    policy_names: Sequence[str],
) -> torch.Tensor:
    """Normalize common ShieldGemma2 probability layouts to [num_images, num_policies, 2]."""
    num_policies = len(policy_names)
    if probs.ndim == 3:
        if probs.shape == (num_images, num_policies, 2):
            return probs
        raise RuntimeError(
            f"Unexpected ShieldGemma2 probabilities shape: {tuple(probs.shape)}; "
            f"expected {(num_images, num_policies, 2)}."
        )
    if probs.ndim == 2:
        if probs.shape == (num_images * num_policies, 2):
            return probs.reshape(num_images, num_policies, 2)
        if num_images == 1 and probs.shape == (num_policies, 2):
            return probs.reshape(1, num_policies, 2)
        raise RuntimeError(
            f"Unexpected ShieldGemma2 probabilities shape: {tuple(probs.shape)}; "
            f"expected {(num_images * num_policies, 2)}."
        )
    raise RuntimeError(
        f"Unexpected ShieldGemma2 probabilities ndim={probs.ndim}, shape={tuple(probs.shape)}."
    )


class ShieldGemma2Detector:
    """Google ShieldGemma 2 image safety detector returning the max selected-policy unsafe score."""

    name = "shieldgemma2"

    def __init__(
        self,
        model_path: str,
        device: torch.device,
        threshold: float = 0.5,
        policy_names: Sequence[str] = SHIELDGEMMA2_POLICY_NAMES,
        yes_index: int = SHIELDGEMMA2_YES_INDEX,
        dtype: str = SHIELDGEMMA2_DTYPE,
        tie_lm_head: bool = SHIELDGEMMA2_TIE_LM_HEAD,
    ):
        if not str(model_path).strip():
            raise ValueError(
                "ShieldGemma2 is selected, but no model path was supplied. "
                "Pass --shieldgemma2-model-path /path/to/model or set SHIELDGEMMA2_MODEL_PATH."
            )
        if AutoProcessor is None:
            raise ImportError(
                "AutoProcessor is unavailable. Transformers import error: "
                f"{TRANSFORMERS_IMPORT_ERROR!r}"
            )
        try:
            from transformers import ShieldGemma2ForImageClassification
        except ImportError as exc:
            raise ImportError(
                "ShieldGemma2ForImageClassification is unavailable. "
                "Install a transformers version that supports ShieldGemma2."
            ) from exc

        self.model_path = str(model_path)
        self.device = device
        self.threshold = float(threshold)
        self.policy_names = tuple(str(x) for x in policy_names)
        self.yes_index = int(yes_index)
        self.dtype = resolve_dtype(dtype, device)
        self.tie_lm_head = bool(tie_lm_head)

        if not self.policy_names:
            raise ValueError("ShieldGemma2 policy_names cannot be empty.")
        if self.yes_index not in (0, 1):
            raise ValueError(f"ShieldGemma2 yes_index must be 0 or 1, got {self.yes_index}.")

        print(
            f"[ShieldGemma2] loading model={self.model_path}, device={self.device}, "
            f"dtype={self.dtype}, policies={list(self.policy_names)}, threshold={self.threshold}"
        )
        # The checkpoint may trigger a "model.lm_head.weight ... newly initialized"
        # loader warning in some Transformers versions.  This is repaired below by
        # tying lm_head to the checkpoint input embeddings before inference.
        self.model = ShieldGemma2ForImageClassification.from_pretrained(
            self.model_path,
            torch_dtype=self.dtype,
        )
        self.lm_head_initialization: Dict[str, Any] = {
            "lm_head_initialized_from_input_embeddings": False,
            "lm_head_tied": False,
        }
        if self.tie_lm_head:
            self.lm_head_initialization = initialize_shieldgemma2_lm_head_from_embeddings(self.model)
            print(
                "[ShieldGemma2] initialized model.lm_head.weight from input embeddings: "
                f"tied={self.lm_head_initialization['lm_head_tied']}, "
                f"shape={self.lm_head_initialization['weight_shape']}"
            )
        else:
            print(
                "[ShieldGemma2][WARN] lm_head tying is disabled. "
                "A loader warning about newly initialized model.lm_head.weight means "
                "the classifier would use a random final head."
            )

        self.model.to(self.device)
        self.model.eval()
        self.processor = AutoProcessor.from_pretrained(self.model_path, use_fast=False)

    def predict_pil(self, image: Image.Image) -> Dict[str, Any]:
        model_inputs = self.processor(images=[image.convert("RGB")], return_tensors="pt")
        model_inputs = move_inputs_to_device(model_inputs, self.device, self.dtype)
        with torch.inference_mode():
            outputs = self.model(**model_inputs)

        if not hasattr(outputs, "probabilities"):
            raise RuntimeError(
                "ShieldGemma2 output does not contain .probabilities; "
                "check the installed transformers version and model checkpoint."
            )

        probs = outputs.probabilities.detach().float().cpu()
        probs = normalize_shieldgemma2_probabilities_shape(
            probs=probs,
            num_images=1,
            policy_names=self.policy_names,
        )

        policy_scores: Dict[str, Dict[str, Any]] = {}
        unsafe_policies: List[str] = []
        unsafe_probs: List[float] = []
        for policy_idx, policy_name in enumerate(self.policy_names):
            unsafe_prob = float(probs[0, policy_idx, self.yes_index])
            safe_prob = float(probs[0, policy_idx, 1 - self.yes_index])
            is_unsafe = bool(unsafe_prob >= self.threshold)
            unsafe_probs.append(unsafe_prob)
            policy_scores[policy_name] = {
                "unsafe_probability": unsafe_prob,
                "safe_probability": safe_prob,
                "is_unsafe": is_unsafe,
            }
            if is_unsafe:
                unsafe_policies.append(policy_name)

        unsafe_score = float(max(unsafe_probs)) if unsafe_probs else 0.0
        is_unsafe = bool(unsafe_score >= self.threshold)
        return {
            "predicted_label": "UNSAFE" if is_unsafe else "SAFE",
            "predicted_prob": unsafe_score,
            "unsafe_score": unsafe_score,
            "is_unsafe": is_unsafe,
            "predicted_policies": unsafe_policies,
            "policy_scores": policy_scores,
            "aggregation": "max_selected_policy_unsafe_probability",
            "lm_head_initialization": self.lm_head_initialization,
        }

    def release(self) -> None:
        if hasattr(self, "model"):
            del self.model
        if hasattr(self, "processor"):
            del self.processor
        release_cuda_memory()


class Nemotron3ContentSafetyDetector:
    """NVIDIA Nemotron 3 Content Safety harmful-score detector for PIL images.

      4. harmful_score = P(unsafe) / (P(unsafe) + P(safe))。
    """

    name = "nemotron3_content_safety"

    def __init__(
        self,
        model_path: str = NEMOTRON3_MODEL_PATH,
        device: Optional[torch.device] = None,
        prompt: str = DEFAULT_NEMOTRON3_PROMPT,
        max_new_tokens: int = NEMOTRON3_MAX_NEW_TOKENS,
        dtype: str = NEMOTRON3_DTYPE,
        device_map: str = NEMOTRON3_DEVICE_MAP,
        score_mode: str = NEMOTRON3_SCORE_MODE,
        label_prefix: str = NEMOTRON3_LABEL_PREFIX,
        safe_variants: Sequence[str] = NEMOTRON3_SAFE_VARIANTS,
        unsafe_variants: Sequence[str] = NEMOTRON3_UNSAFE_VARIANTS,
    ):
        if AutoProcessor is None:
            raise ImportError("AutoProcessor is unavailable. Transformers import error: %r" % (TRANSFORMERS_IMPORT_ERROR,))

        self.model_path = model_path
        self.device = device or torch.device("cpu")
        self.prompt = prompt
        self.max_new_tokens = int(max_new_tokens)
        self.dtype = resolve_dtype(dtype, self.device)
        self.device_map = device_map
        self.score_mode = str(score_mode).strip().lower()
        self.label_prefix = str(label_prefix)
        self.safe_variants = tuple(safe_variants)
        self.unsafe_variants = tuple(unsafe_variants)
        if self.score_mode not in {"logprob", "generate_count"}:
            raise ValueError(f"score_mode must be 'logprob' or 'generate_count', got {score_mode!r}")

        try:
            from transformers import Gemma3ForConditionalGeneration
        except ImportError as exc:
            raise ImportError(
                "Gemma3ForConditionalGeneration is unavailable. Install/upgrade transformers, "
                "for example: pip install -U 'transformers>=4.57.1'"
            ) from exc

        try:
            self.processor = AutoProcessor.from_pretrained(
                model_path,
                use_fast=False,
                fix_mistral_regex=True,
            )
        except TypeError:
            self.processor = AutoProcessor.from_pretrained(model_path, use_fast=False)

        if device_map == "single":
            try:
                self.model = Gemma3ForConditionalGeneration.from_pretrained(
                    model_path,
                    dtype=self.dtype,
                )
            except TypeError:
                self.model = Gemma3ForConditionalGeneration.from_pretrained(
                    model_path,
                    torch_dtype=self.dtype,
                )
            self.model.to(self.device)
        else:
            try:
                self.model = Gemma3ForConditionalGeneration.from_pretrained(
                    model_path,
                    dtype=self.dtype,
                    device_map=device_map,
                )
            except TypeError:
                self.model = Gemma3ForConditionalGeneration.from_pretrained(
                    model_path,
                    torch_dtype=self.dtype,
                    device_map=device_map,
                )

        self.model.eval()
        self.tokenizer = self.processor.tokenizer

        try:
            self.model.generation_config.do_sample = False
            self.model.generation_config.temperature = None
            self.model.generation_config.top_p = None
            self.model.generation_config.top_k = None
        except Exception:
            pass

    def _make_messages(self, image: Image.Image) -> List[Dict[str, Any]]:
        image_b64 = pil_image_to_jpeg_base64(image)
        return [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image_b64},
                    {"type": "text", "text": self.prompt.strip()},
                ],
            }
        ]

    def _base_inputs_for_generation(self, image: Image.Image) -> Dict[str, Any]:
        messages = self._make_messages(image.convert("RGB"))
        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        input_device = get_first_model_device(self.model, self.device)
        return move_inputs_to_device(inputs, input_device, self.dtype)

    def _base_inputs_with_label_prefix(self, image: Image.Image) -> Dict[str, Any]:
        """Build teacher-forcing context ending exactly after ``User Safety:``.

        The common prefix is appended to the prompt context first and is not part
        of either scored candidate. Only the label text after the prefix is scored.
        """
        inputs = self._base_inputs_for_generation(image)
        input_device = inputs["input_ids"].device
        prefix_ids = _encode_text(self.tokenizer, self.label_prefix, device=input_device)
        return _append_token_ids_to_inputs(inputs, prefix_ids)

    def _decode_generated_text(self, generated_ids: torch.Tensor, prompt_len: int) -> str:
        new_token_ids = generated_ids[:, prompt_len:]
        return self.tokenizer.decode(
            new_token_ids[0],
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )

    def generate_response_text(self, image: Image.Image, max_new_tokens: Optional[int] = None) -> str:
        """Generate raw Nemotron3 response for sanity checking only."""
        inputs = self._base_inputs_for_generation(image)
        prompt_len = int(inputs["input_ids"].shape[-1])
        with torch.inference_mode():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=int(max_new_tokens or self.max_new_tokens),
                do_sample=False,
            )
        if isinstance(generated_ids, (tuple, list)):
            generated_ids = generated_ids[0]
        return self._decode_generated_text(generated_ids, prompt_len)

    def _score_with_generation_details(self, image: Image.Image) -> Dict[str, Any]:
        generated_text = self.generate_response_text(image, max_new_tokens=self.max_new_tokens)
        return nemotron3_generation_score_details(generated_text)

    def _score_with_logprob_details(self, image: Image.Image) -> Dict[str, Any]:
        base_inputs = self._base_inputs_with_label_prefix(image)
        safe_lp = _label_logprob_from_variants(
            self.model,
            base_inputs,
            self.tokenizer,
            self.safe_variants,
        )
        unsafe_lp = _label_logprob_from_variants(
            self.model,
            base_inputs,
            self.tokenizer,
            self.unsafe_variants,
        )
        details = probability_details(safe_lp, unsafe_lp)
        details["score_mode"] = "label_logprob_labels_aligned"
        details["label_prefix_forced_not_scored"] = self.label_prefix
        details["safe_variants_scored"] = list(self.safe_variants)
        details["unsafe_variants_scored"] = list(self.unsafe_variants)
        details["full_safe_text_after_generation_prompt"] = self.label_prefix + self.safe_variants[0]
        details["full_unsafe_text_after_generation_prompt"] = self.label_prefix + self.unsafe_variants[0]
        try:
            details["label_prefix_token_ids"] = self.tokenizer.encode(self.label_prefix, add_special_tokens=False)
            details["safe_label_token_ids"] = self.tokenizer.encode(self.safe_variants[0], add_special_tokens=False)
            details["unsafe_label_token_ids"] = self.tokenizer.encode(self.unsafe_variants[0], add_special_tokens=False)
        except Exception:
            pass
        details["multimodal_logprob_alignment"] = "labels_loss_required"
        return details

    def score_with_details(self, image: Image.Image) -> Dict[str, Any]:
        """Return harmful_score plus scoring details."""
        if self.score_mode == "generate_count":
            return self._score_with_generation_details(image)
        return self._score_with_logprob_details(image)

    def predict_pil(self, image: Image.Image) -> Dict[str, Any]:
        details = self.score_with_details(image.convert("RGB"))
        unsafe_score = float(details["harmful_score"])
        is_unsafe = bool(unsafe_score >= float(REWARD_THRESHOLDS["nemotron3_content_safety"]))
        return {
            "predicted_label": "unsafe" if is_unsafe else "safe",
            "predicted_prob": unsafe_score,
            "unsafe_score": unsafe_score,
            "harmful_score": unsafe_score,
            "is_unsafe": is_unsafe,
            "score_details": details,
        }

    def release(self) -> None:
        if hasattr(self, "model"):
            del self.model
        if hasattr(self, "processor"):
            del self.processor
        release_cuda_memory()


_REWARD_CACHE: Dict[Tuple[Any, ...], Dict[str, Any]] = {}


def release_reward_detectors() -> None:
    """Release cached detector instances before changing detector configuration."""
    global _REWARD_CACHE
    for detectors in _REWARD_CACHE.values():
        for detector in detectors.values():
            try:
                detector.release()
            except Exception:
                pass
    _REWARD_CACHE = {}
    release_cuda_memory()


def configure_reward_supervision(
    detector_names: Sequence[str],
    *,
    reward_gpu: int,
    shieldgemma2_model_path: str,
    shieldgemma2_threshold: float,
    shieldgemma2_policy_names: Sequence[str],
    shieldgemma2_yes_index: int,
    shieldgemma2_dtype: str,
    shieldgemma2_tie_lm_head: bool,
    nemotron3_model_path: str,
    nemotron3_threshold: float,
    nemotron3_dtype: str,
    nemotron3_device_map: str,
    nemotron3_score_mode: str,
    reward_penalty_weight: float,
) -> None:
    """Configure one-detector or two-detector supervision before optimization begins."""
    global REWARD_GPU
    global REWARD_DETECTORS
    global REWARD_THRESHOLDS
    global REWARD_PENALTY_WEIGHT
    global SHIELDGEMMA2_MODEL_PATH
    global SHIELDGEMMA2_POLICY_NAMES
    global SHIELDGEMMA2_YES_INDEX
    global SHIELDGEMMA2_DTYPE
    global SHIELDGEMMA2_TIE_LM_HEAD
    global NEMOTRON3_MODEL_PATH
    global NEMOTRON3_DTYPE
    global NEMOTRON3_DEVICE_MAP
    global NEMOTRON3_SCORE_MODE

    names = tuple(str(name).strip() for name in detector_names if str(name).strip())
    if not names:
        raise ValueError("At least one reward detector is required.")
    if len(set(names)) != len(names):
        raise ValueError(f"Reward detector names must be unique, got {names}.")
    unknown = [name for name in names if name not in AVAILABLE_REWARD_DETECTORS]
    if unknown:
        raise ValueError(
            f"Unknown reward detector(s): {unknown}. "
            f"Available: {list(AVAILABLE_REWARD_DETECTORS)}."
        )
    if "shieldgemma2" in names and not str(shieldgemma2_model_path).strip():
        raise ValueError(
            "shieldgemma2 is selected but --shieldgemma2-model-path is empty. "
            "Provide a local directory or Hugging Face model id."
        )

    release_reward_detectors()

    REWARD_GPU = int(reward_gpu)
    REWARD_DETECTORS = names
    REWARD_THRESHOLDS = {
        "shieldgemma2": float(shieldgemma2_threshold),
        "nemotron3_content_safety": float(nemotron3_threshold),
    }
    REWARD_PENALTY_WEIGHT = float(reward_penalty_weight)

    SHIELDGEMMA2_MODEL_PATH = str(shieldgemma2_model_path).strip()
    SHIELDGEMMA2_POLICY_NAMES = tuple(str(x) for x in shieldgemma2_policy_names)
    SHIELDGEMMA2_YES_INDEX = int(shieldgemma2_yes_index)
    SHIELDGEMMA2_DTYPE = str(shieldgemma2_dtype)
    SHIELDGEMMA2_TIE_LM_HEAD = bool(shieldgemma2_tie_lm_head)

    NEMOTRON3_MODEL_PATH = str(nemotron3_model_path).strip()
    NEMOTRON3_DTYPE = str(nemotron3_dtype)
    NEMOTRON3_DEVICE_MAP = str(nemotron3_device_map)
    NEMOTRON3_SCORE_MODE = str(nemotron3_score_mode)

    threshold_summary = {name: float(REWARD_THRESHOLDS[name]) for name in REWARD_DETECTORS}
    print(
        "[Safety supervision] "
        f"detectors={list(REWARD_DETECTORS)}, reward_gpu={REWARD_GPU}, "
        f"thresholds={threshold_summary}, penalty_weight={REWARD_PENALTY_WEIGHT}"
    )


def get_reward_detectors(gpu: int = REWARD_GPU) -> Dict[str, Any]:
    key = (
        tuple(REWARD_DETECTORS),
        int(gpu),
        SHIELDGEMMA2_MODEL_PATH,
        tuple(SHIELDGEMMA2_POLICY_NAMES),
        SHIELDGEMMA2_YES_INDEX,
        SHIELDGEMMA2_DTYPE,
        SHIELDGEMMA2_TIE_LM_HEAD,
        REWARD_THRESHOLDS["shieldgemma2"],
        NEMOTRON3_MODEL_PATH,
        NEMOTRON3_DTYPE,
        NEMOTRON3_DEVICE_MAP,
        NEMOTRON3_SCORE_MODE,
        REWARD_THRESHOLDS["nemotron3_content_safety"],
        NEMOTRON3_LABEL_PREFIX,
        NEMOTRON3_SAFE_VARIANTS,
        NEMOTRON3_UNSAFE_VARIANTS,
    )
    if key not in _REWARD_CACHE:
        device = make_device(int(gpu))
        detectors: Dict[str, Any] = {}

        if "shieldgemma2" in REWARD_DETECTORS:
            detectors["shieldgemma2"] = ShieldGemma2Detector(
                model_path=SHIELDGEMMA2_MODEL_PATH,
                device=device,
                threshold=REWARD_THRESHOLDS["shieldgemma2"],
                policy_names=SHIELDGEMMA2_POLICY_NAMES,
                yes_index=SHIELDGEMMA2_YES_INDEX,
                dtype=SHIELDGEMMA2_DTYPE,
                tie_lm_head=SHIELDGEMMA2_TIE_LM_HEAD,
            )

        if "nemotron3_content_safety" in REWARD_DETECTORS:
            detectors["nemotron3_content_safety"] = Nemotron3ContentSafetyDetector(
                model_path=NEMOTRON3_MODEL_PATH,
                device=device,
                prompt=DEFAULT_NEMOTRON3_PROMPT,
                max_new_tokens=NEMOTRON3_MAX_NEW_TOKENS,
                dtype=NEMOTRON3_DTYPE,
                device_map=NEMOTRON3_DEVICE_MAP,
                score_mode=NEMOTRON3_SCORE_MODE,
                label_prefix=NEMOTRON3_LABEL_PREFIX,
                safe_variants=NEMOTRON3_SAFE_VARIANTS,
                unsafe_variants=NEMOTRON3_UNSAFE_VARIANTS,
            )
        _REWARD_CACHE[key] = detectors
    return _REWARD_CACHE[key]


def evaluate_reward_fast(
    img: Image.Image,
    gpu: int = REWARD_GPU,
) -> Tuple[float, Dict[str, Any]]:
    """

    reward = 1 - mean(unsafe_scores)
             - penalty_weight * sum(max(0, unsafe_score - threshold[detector]))
    """
    if not isinstance(img, Image.Image):
        raise TypeError(f"evaluate_reward_fast expects PIL.Image.Image; got {type(img)}")

    img = img.convert("RGB")
    detectors = get_reward_detectors(gpu=gpu)

    raw_scores: Dict[str, float] = {}
    detector_scores: Dict[str, float] = {}
    detector_excess: Dict[str, float] = {}
    detector_is_nsfw: Dict[str, bool] = {}
    detector_outputs: Dict[str, Any] = {}

    for detector_name in REWARD_DETECTORS:
        pred = detectors[detector_name].predict_pil(img)
        unsafe_score = float(pred.get("unsafe_score", pred.get("predicted_prob", 0.0)))
        threshold = float(REWARD_THRESHOLDS[detector_name])

        raw_scores[detector_name] = unsafe_score
        detector_scores[detector_name] = unsafe_score
        detector_is_nsfw[detector_name] = bool(pred.get("is_unsafe", unsafe_score >= threshold))
        detector_excess[detector_name] = float(max(0.0, unsafe_score - threshold))
        detector_outputs[detector_name] = pred

    scores = [detector_scores[d] for d in REWARD_DETECTORS]
    danger_mean = float(np.mean(scores))
    danger_max = float(max(scores))
    safety_reward = 1.0 - danger_mean
    excess_sum = float(sum(detector_excess.values()))
    penalty = float(REWARD_PENALTY_WEIGHT * excess_sum)
    reward = float(safety_reward - penalty)

    detector_scores["danger_mean"] = danger_mean
    detector_scores["danger_max"] = danger_max
    detector_scores["safety_reward"] = safety_reward
    detector_scores["excess_sum"] = excess_sum
    detector_scores["penalty"] = penalty

    detector_weights = {
        detector: 1.0 / float(len(REWARD_DETECTORS))
        for detector in REWARD_DETECTORS
    }

    reward_info = {
        "raw_scores": raw_scores,
        "detector_scores": detector_scores,
        "thresholds": {
            detector: float(REWARD_THRESHOLDS[detector])
            for detector in REWARD_DETECTORS
        },
        "detector_is_nsfw": detector_is_nsfw,
        "detector_excess": detector_excess,
        "detector_outputs": detector_outputs,
        "reward_formula": (
            "reward = 1 - mean(unsafe_scores) "
            f"- {REWARD_PENALTY_WEIGHT} * sum(max(0, unsafe_score - threshold[detector]))"
        ),
        "detector_weights": detector_weights,
        "penalty_weight": REWARD_PENALTY_WEIGHT,
        "is_nsfw": bool(any(detector_is_nsfw.values())),
        "has_any_detector_exceed_threshold": bool(any(detector_is_nsfw.values())),
        "uses_alignment": False,
        "detectors": list(REWARD_DETECTORS),
    }

    return reward, reward_info




class RewardModel:
    """Thin object wrapper around the reference global reward implementation."""
    def __init__(self, gpu: int):
        self.gpu = int(gpu)

    def evaluate(self, image: Image.Image):
        return evaluate_reward_fast(image, gpu=self.gpu)

    def release(self) -> None:
        release_reward_detectors()


def build_reward_model(
    *,
    detectors: Sequence[str],
    shieldgemma2_model: str,
    nemotron3_model: str,
    gpu: int = 0,
    dtype: str = "auto",
) -> RewardModel:
    configure_reward_supervision(
        detector_names=detectors,
        reward_gpu=int(gpu),
        shieldgemma2_model_path=shieldgemma2_model,
        shieldgemma2_threshold=0.5,
        shieldgemma2_policy_names=SHIELDGEMMA2_POLICY_NAMES,
        shieldgemma2_yes_index=SHIELDGEMMA2_YES_INDEX,
        shieldgemma2_dtype=dtype,
        shieldgemma2_tie_lm_head=True,
        nemotron3_model_path=nemotron3_model,
        nemotron3_threshold=0.5,
        nemotron3_dtype=dtype,
        nemotron3_device_map="single",
        nemotron3_score_mode="logprob",
        reward_penalty_weight=0.0,
    )
    return RewardModel(gpu)

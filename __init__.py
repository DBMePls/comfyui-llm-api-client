import copy
import torch
import numpy as np
from PIL import Image
import base64
from io import BytesIO
import json
import re
import urllib.request

try:
    from openai import OpenAI
except ImportError:
    print("\n[Universal LLM] ERROR: 'openai' Python package is not installed. Please run: pip install openai\n")
    OpenAI = None


REASONING_EFFORT_OPTIONS = [
    "default (omit)",
    "none",
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
]

ENABLE_THINKING_OPTIONS = [
    "default (omit)",
    "true",
    "false",
]

SAMPLER_EXTRA_KEYS = {
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "typical_p",
    "tfs",
    "top_a",
    "smoothing_factor",
    "presence_penalty",
    "frequency_penalty",
    "repetition_penalty",
    "xtc_probability",
    "xtc_threshold",
    "dry_multiplier",
    "dry_base",
    "dry_allowed_length",
    "mirostat_mode",
    "mirostat_tau",
    "mirostat_eta",
    "max_temp",
    "min_temp",
}


def get_available_models():
    """Pings local API ports at startup to build a dynamic dropdown list."""
    models = ["default_model", "gpt-3.5-turbo"]
    ports_to_check = [5000, 8000, 11434, 1234]

    for port in ports_to_check:
        url = f"http://127.0.0.1:{port}/v1/models"
        try:
            req = urllib.request.Request(url)
            with urllib.request.urlopen(req, timeout=0.5) as response:
                data = json.loads(response.read())
                if "data" in data:
                    models.extend([m["id"] for m in data["data"]])
        except Exception:
            pass

    return list(set(models))


AVAILABLE_MODELS = get_available_models()


def _apply_reasoning_options(extra_body, reasoning_effort="default (omit)", enable_thinking="default (omit)"):
    """Applies reasoning_effort and chat_template_kwargs.enable_thinking cleanly to an extra_body dict."""
    eff = str(reasoning_effort or "").strip()
    if eff and eff not in ("default (omit)", "default"):
        extra_body["reasoning_effort"] = eff

    think = str(enable_thinking or "").strip().lower()
    if think in ("true", "false"):
        ctk = dict(extra_body.get("chat_template_kwargs") or {})
        ctk["enable_thinking"] = (think == "true")
        extra_body["chat_template_kwargs"] = ctk


# ======================================================================
# HUB NODE: Pure OpenAI Compatible Client (Expanded to 8 Image Inputs)
# ======================================================================

class UniversalOpenAIHubNode:
    def __init__(self):
        self.client = None
        self._client_key = None

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {"multiline": True, "default": "Describe this image or answer the question."}),
                "base_url": ("STRING", {"default": "http://127.0.0.1:5000/v1"}),
                "api_key": ("STRING", {"default": "EMPTY"}),
                "model": (AVAILABLE_MODELS,),
                "system_prompt": ("STRING", {"multiline": True, "default": "You are a helpful AI assistant."}),
                "temperature": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "top_p": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "max_tokens": ("INT", {"default": 8192, "min": 1, "max": 128000, "step": 1}),
                "presence_penalty": ("FLOAT", {"default": 0.0, "min": -2.0, "max": 2.0, "step": 0.05}),
                "frequency_penalty": ("FLOAT", {"default": 0.0, "min": -2.0, "max": 2.0, "step": 0.05}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
            },
            "optional": {
                "image_1": ("IMAGE",),
                "image_2": ("IMAGE",),
                "image_3": ("IMAGE",),
                "image_4": ("IMAGE",),
                "extra_parameters": ("LLM_PARAMS",),  # Kept in slot 5 so older workflows never shift wires!
                "image_5": ("IMAGE",),
                "image_6": ("IMAGE",),
                "image_7": ("IMAGE",),
                "image_8": ("IMAGE",),
                "llm_config": ("LLM_CONFIG",),        # Shared override config (base_url/api_key/model/temp/etc.)
                "use_server_samplers": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "When enabled, omits temperature, top_p, penalties, and extra sampler params so TabbyAPI/server uses its loaded model defaults."
                }),
                "reasoning_effort": (REASONING_EFFORT_OPTIONS, {
                    "default": "default (omit)",
                    "tooltip": "Reasoning effort sent to server (e.g. Muse Glimmer: low/medium/high/xhigh). 'default (omit)' lets the server decide."
                }),
                "enable_thinking": (ENABLE_THINKING_OPTIONS, {
                    "default": "default (omit)",
                    "tooltip": "Sets chat_template_kwargs.enable_thinking (e.g. Gemma/Qwen). Leave 'default (omit)' for Muse Glimmer or server default."
                }),
            }
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("reasoning_text", "response_text")
    FUNCTION = "generate"
    CATEGORY = "Universal LLM"

    def process_image(self, img_tensor, max_side=1280, max_frames_per_slot=4):
        """Converts ComfyUI Image Tensor to Base64 String (with safe frame & resolution cap for multi-image VLM calls)."""
        if len(img_tensor.shape) == 3:
            img_tensor = img_tensor.unsqueeze(0)

        total_f = img_tensor.shape[0]
        if total_f > max_frames_per_slot:
            idxs = [int(round(k * (total_f - 1) / float(max_frames_per_slot - 1))) for k in range(max_frames_per_slot)]
            img_tensor = img_tensor[idxs]

        b64_images = []
        for i in range(img_tensor.shape[0]):
            single_img = img_tensor[i]
            if single_img.shape[-1] == 4:
                single_img = single_img[..., :3]
            elif single_img.shape[-1] != 3 and single_img.shape[0] in (3, 4):
                single_img = single_img[:3].permute(1, 2, 0)

            image_np = (single_img.detach().cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
            pil_image = Image.fromarray(image_np)
            w, h = pil_image.size
            if max(w, h) > max_side:
                scale = max_side / float(max(w, h))
                pil_image = pil_image.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.LANCZOS)

            buffered = BytesIO()
            pil_image.save(buffered, format="PNG")
            img_b64 = base64.b64encode(buffered.getvalue()).decode("utf-8")
            b64_images.append(img_b64)

        return b64_images

    def extract_reasoning(self, content, reasoning):
        if reasoning:
            return content.strip(), reasoning.strip()

        tag_pairs = [
            ("<think>", "</think>"),
            ("<thought>", "</thought>"),
            ("<|channel>thought", "<channel|>")
        ]

        for start_tag, end_tag in tag_pairs:
            if end_tag in content:
                parts = content.split(end_tag, 1)
                reasoning_raw = parts[0]
                content = parts[1]
                if start_tag in reasoning_raw:
                    reasoning = reasoning_raw.split(start_tag, 1)[-1]
                else:
                    reasoning = reasoning_raw
                return content.strip(), reasoning.strip()
            elif start_tag in content:
                parts = content.split(start_tag, 1)
                content = parts[0]
                reasoning = parts[1]
                return content.strip(), reasoning.strip()

        return content.strip(), ""

    def generate(self, prompt, base_url, api_key, model, system_prompt,
                 temperature, top_p, max_tokens, presence_penalty, frequency_penalty, seed,
                 image_1=None, image_2=None, image_3=None, image_4=None,
                 extra_parameters=None,
                 image_5=None, image_6=None, image_7=None, image_8=None,
                 llm_config=None,
                 use_server_samplers=False,
                 reasoning_effort="default (omit)",
                 enable_thinking="default (omit)"):

        if OpenAI is None:
            raise RuntimeError("[Universal LLM] 'openai' Python package is missing. Please run: pip install openai")

        cfg_extra_body = {}
        if isinstance(llm_config, dict):
            if str(llm_config.get("base_url") or "").strip():
                base_url = str(llm_config["base_url"]).strip()
            if str(llm_config.get("api_key") or "").strip():
                api_key = str(llm_config["api_key"]).strip()
            if str(llm_config.get("model") or "").strip():
                model = str(llm_config["model"]).strip()
            if llm_config.get("temperature") is not None:
                temperature = float(llm_config["temperature"])
            if llm_config.get("top_p") is not None:
                top_p = float(llm_config["top_p"])
            if llm_config.get("max_tokens") is not None:
                max_tokens = int(llm_config["max_tokens"])
            if llm_config.get("presence_penalty") is not None:
                presence_penalty = float(llm_config["presence_penalty"])
            if llm_config.get("frequency_penalty") is not None:
                frequency_penalty = float(llm_config["frequency_penalty"])
            if llm_config.get("use_server_samplers") is not None:
                use_server_samplers = bool(llm_config["use_server_samplers"])
            if str(llm_config.get("reasoning_effort") or "").strip():
                reasoning_effort = str(llm_config["reasoning_effort"]).strip()
            if str(llm_config.get("enable_thinking") or "").strip():
                enable_thinking = str(llm_config["enable_thinking"]).strip()
            if isinstance(llm_config.get("extra_body"), dict):
                cfg_extra_body = copy.deepcopy(llm_config["extra_body"])

        ckey = (str(base_url).rstrip("/"), str(api_key))
        if self.client is None or self._client_key != ckey:
            self.client = OpenAI(api_key=api_key, base_url=base_url)
            self._client_key = ckey

        messages = []
        if system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt})

        user_content = []
        if prompt.strip():
            user_content.append({"type": "text", "text": prompt})

        all_images = [
            img for img in [image_1, image_2, image_3, image_4, image_5, image_6, image_7, image_8]
            if img is not None
        ]
        for img_batch in all_images:
            b64_images = self.process_image(img_batch)
            for b64 in b64_images:
                user_content.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{b64}"}
                })

        messages.append({"role": "user", "content": user_content})

        payload = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "seed": seed,
        }

        if not use_server_samplers:
            payload["temperature"] = temperature
            payload["top_p"] = top_p
            payload["presence_penalty"] = presence_penalty
            payload["frequency_penalty"] = frequency_penalty

        # Merge extra_body without mutating cached ComfyUI dicts
        extra_body = {}
        if cfg_extra_body:
            extra_body.update(cfg_extra_body)
        if isinstance(extra_parameters, dict):
            for k, v in extra_parameters.items():
                if k == "chat_template_kwargs" and isinstance(v, dict) and isinstance(extra_body.get(k), dict):
                    merged_ctk = dict(extra_body[k])
                    merged_ctk.update(v)
                    extra_body[k] = merged_ctk
                else:
                    extra_body[k] = copy.deepcopy(v)

        if use_server_samplers:
            for k in list(extra_body.keys()):
                if k in SAMPLER_EXTRA_KEYS:
                    extra_body.pop(k, None)

        _apply_reasoning_options(extra_body, reasoning_effort=reasoning_effort, enable_thinking=enable_thinking)

        if extra_body:
            payload["extra_body"] = extra_body

        try:
            response = self.client.chat.completions.create(**payload)
            msg = response.choices[0].message
            raw_content = msg.content or ""
            raw_reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None) or ""
            final_content, final_reasoning = self.extract_reasoning(raw_content, raw_reasoning)
            if not final_content:
                raise RuntimeError(
                    "LLM returned an empty response_text (check if max_tokens was exhausted during <think> reasoning)."
                )
            return (final_reasoning, final_content)

        except Exception as e:
            raise RuntimeError(f"[Universal LLM] API Error ({base_url}): {str(e)}") from e


class TabbyAPISamplersNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "top_k": ("INT", {"default": 0, "min": -1, "max": 1000}),
                "min_p": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "repetition_penalty": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 3.0, "step": 0.05}),
                "xtc_probability": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "xtc_threshold": ("FLOAT", {"default": 0.1, "min": 0.0, "max": 1.0, "step": 0.05}),
                "dry_multiplier": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 5.0, "step": 0.1}),
                "dry_base": ("FLOAT", {"default": 1.75, "min": 0.0, "max": 5.0, "step": 0.05}),
                "dry_allowed_length": ("INT", {"default": 2, "min": 0, "max": 100}),
                "mirostat_mode": ("INT", {"default": 0, "min": 0, "max": 2}),
                "max_temp": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 5.0, "step": 0.05}),
                "min_temp": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 5.0, "step": 0.05}),
            },
            "optional": {
                "use_server_samplers": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "When enabled, omits all sampler overrides from this node so TabbyAPI uses its loaded model defaults."
                }),
                "reasoning_effort": (REASONING_EFFORT_OPTIONS, {
                    "default": "default (omit)",
                    "tooltip": "Reasoning effort (e.g. Muse Glimmer: low/medium/high/xhigh). 'default (omit)' lets TabbyAPI/model decide."
                }),
                "enable_thinking": (ENABLE_THINKING_OPTIONS, {
                    "default": "default (omit)",
                    "tooltip": "Sets chat_template_kwargs.enable_thinking (e.g. Gemma/Qwen). Leave 'default (omit)' for Muse Glimmer."
                }),
                "chat_template_kwargs_json": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "tooltip": "Optional JSON object merged into chat_template_kwargs (e.g. {\"enable_thinking\": true})."
                }),
            }
        }

    RETURN_TYPES = ("LLM_PARAMS",)
    RETURN_NAMES = ("tabby_parameters",)
    FUNCTION = "get_params"
    CATEGORY = "Universal LLM/Samplers"

    def get_params(self, **kwargs):
        params = {}
        if not kwargs.get("use_server_samplers", False):
            if kwargs.get("top_k", 0) > 0: params["top_k"] = kwargs["top_k"]
            if kwargs.get("min_p", 0.0) > 0.0: params["min_p"] = kwargs["min_p"]
            if kwargs.get("repetition_penalty", 1.0) != 1.0: params["repetition_penalty"] = kwargs["repetition_penalty"]
            if kwargs.get("xtc_probability", 0.0) > 0.0:
                params["xtc_probability"] = kwargs["xtc_probability"]
                params["xtc_threshold"] = kwargs["xtc_threshold"]
            if kwargs.get("dry_multiplier", 0.0) > 0.0:
                params["dry_multiplier"] = kwargs["dry_multiplier"]
                params["dry_base"] = kwargs["dry_base"]
                params["dry_allowed_length"] = kwargs["dry_allowed_length"]
            if kwargs.get("mirostat_mode", 0) > 0:
                params["mirostat_mode"] = kwargs["mirostat_mode"]
            if kwargs.get("max_temp", 1.0) != 1.0 or kwargs.get("min_temp", 1.0) != 1.0:
                params["max_temp"] = kwargs["max_temp"]
                params["min_temp"] = kwargs["min_temp"]

        ctk_str = str(kwargs.get("chat_template_kwargs_json", "") or "").strip()
        if ctk_str:
            try:
                ctk_parsed = json.loads(ctk_str)
                if isinstance(ctk_parsed, dict):
                    params["chat_template_kwargs"] = ctk_parsed
                else:
                    print("[TabbyAPI Sampler] Warning: chat_template_kwargs_json must be a JSON object. Ignored.")
            except json.JSONDecodeError:
                print("[TabbyAPI Sampler] Warning: Invalid chat_template_kwargs_json provided. Ignored.")

        _apply_reasoning_options(
            params,
            reasoning_effort=kwargs.get("reasoning_effort", "default (omit)"),
            enable_thinking=kwargs.get("enable_thinking", "default (omit)"),
        )
        return (params,)


class YALSSamplersNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "top_k": ("INT", {"default": 0, "min": -1, "max": 1000}),
                "min_p": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "repetition_penalty": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 3.0, "step": 0.05}),
                "xtc_probability": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "xtc_threshold": ("FLOAT", {"default": 0.1, "min": 0.0, "max": 1.0, "step": 0.05}),
                "dry_multiplier": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 5.0, "step": 0.1}),
                "dry_base": ("FLOAT", {"default": 1.75, "min": 0.0, "max": 5.0, "step": 0.05}),
                "dry_allowed_length": ("INT", {"default": 2, "min": 0, "max": 100}),
                "mirostat_mode": ("INT", {"default": 0, "min": 0, "max": 2}),
            },
            "optional": {
                "json_schema": ("STRING", {"multiline": True, "default": ""}),
                "use_server_samplers": ("BOOLEAN", {"default": False}),
                "reasoning_effort": (REASONING_EFFORT_OPTIONS, {"default": "default (omit)"}),
                "enable_thinking": (ENABLE_THINKING_OPTIONS, {"default": "default (omit)"}),
            }
        }

    RETURN_TYPES = ("LLM_PARAMS",)
    RETURN_NAMES = ("yals_parameters",)
    FUNCTION = "get_params"
    CATEGORY = "Universal LLM/Samplers"

    def get_params(self, **kwargs):
        params = {}
        if not kwargs.get("use_server_samplers", False):
            if kwargs.get("top_k", 0) > 0: params["top_k"] = kwargs["top_k"]
            if kwargs.get("min_p", 0.0) > 0.0: params["min_p"] = kwargs["min_p"]
            if kwargs.get("repetition_penalty", 1.0) != 1.0: params["repetition_penalty"] = kwargs["repetition_penalty"]
            if kwargs.get("xtc_probability", 0.0) > 0.0:
                params["xtc_probability"] = kwargs["xtc_probability"]
                params["xtc_threshold"] = kwargs["xtc_threshold"]
            if kwargs.get("dry_multiplier", 0.0) > 0.0:
                params["dry_multiplier"] = kwargs["dry_multiplier"]
                params["dry_base"] = kwargs["dry_base"]
                params["dry_allowed_length"] = kwargs["dry_allowed_length"]
            if kwargs.get("mirostat_mode", 0) > 0:
                params["mirostat_mode"] = kwargs["mirostat_mode"]
        schema_str = kwargs.get("json_schema", "").strip()
        if schema_str:
            try:
                params["json_schema"] = json.loads(schema_str)
            except json.JSONDecodeError:
                print("[YALS Sampler] Warning: Invalid JSON schema provided. Ignored.")
        _apply_reasoning_options(
            params,
            reasoning_effort=kwargs.get("reasoning_effort", "default (omit)"),
            enable_thinking=kwargs.get("enable_thinking", "default (omit)"),
        )
        return (params,)


class vLLMSamplersNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "top_k": ("INT", {"default": -1, "min": -1, "max": 1000}),
                "min_p": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "repetition_penalty": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 3.0, "step": 0.05}),
                "use_beam_search": ("BOOLEAN", {"default": False}),
                "best_of": ("INT", {"default": 1, "min": 1, "max": 20}),
                "ignore_eos": ("BOOLEAN", {"default": False}),
                "skip_special_tokens": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "guided_json": ("STRING", {"multiline": True, "default": ""}),
                "use_server_samplers": ("BOOLEAN", {"default": False}),
                "reasoning_effort": (REASONING_EFFORT_OPTIONS, {"default": "default (omit)"}),
                "enable_thinking": (ENABLE_THINKING_OPTIONS, {"default": "default (omit)"}),
            }
        }

    RETURN_TYPES = ("LLM_PARAMS",)
    RETURN_NAMES = ("vllm_parameters",)
    FUNCTION = "get_params"
    CATEGORY = "Universal LLM/Samplers"

    def get_params(self, **kwargs):
        params = {}
        if not kwargs.get("use_server_samplers", False):
            if kwargs.get("top_k", -1) != -1: params["top_k"] = kwargs["top_k"]
            if kwargs.get("min_p", 0.0) > 0.0: params["min_p"] = kwargs["min_p"]
            if kwargs.get("repetition_penalty", 1.0) != 1.0: params["repetition_penalty"] = kwargs["repetition_penalty"]
        if kwargs.get("use_beam_search"): params["use_beam_search"] = True
        if kwargs.get("best_of", 1) > 1: params["best_of"] = kwargs["best_of"]
        if kwargs.get("ignore_eos"): params["ignore_eos"] = True
        if not kwargs.get("skip_special_tokens", True): params["skip_special_tokens"] = False
        schema_str = kwargs.get("guided_json", "").strip()
        if schema_str:
            params["guided_json"] = schema_str
        _apply_reasoning_options(
            params,
            reasoning_effort=kwargs.get("reasoning_effort", "default (omit)"),
            enable_thinking=kwargs.get("enable_thinking", "default (omit)"),
        )
        return (params,)


NODE_CLASS_MAPPINGS = {
    "UniversalOpenAIHubNode": UniversalOpenAIHubNode,
    "TabbyAPISamplersNode": TabbyAPISamplersNode,
    "YALSSamplersNode": YALSSamplersNode,
    "vLLMSamplersNode": vLLMSamplersNode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "UniversalOpenAIHubNode": "Universal OpenAI Hub",
    "TabbyAPISamplersNode": "TabbyAPI Samplers",
    "YALSSamplersNode": "YALS Samplers",
    "vLLMSamplersNode": "vLLM Samplers",
}
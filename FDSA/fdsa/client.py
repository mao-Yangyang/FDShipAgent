"""Minimal compatible Chat Completions client. Never log credentials or bodies."""
import json
import math
import os
import urllib.error
import urllib.request
from pathlib import Path

BASE_URL = "https://maas.qianwenaiapi.com/compatible-mode/v1"


class APIError(RuntimeError):
    pass


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise APIError("API 重定向被拒绝，避免凭据发送至其他地址。")


class Client:
    def __init__(self, key_file, model=None, timeout=45):
        key = os.environ.get("FDSA_API_KEY", "").strip()
        if not key:
            try:
                key = Path(key_file).read_text(encoding="utf-8-sig").strip()
            except OSError:
                raise APIError("无法读取 API-Key.txt。") from None
        if not key or any(c.isspace() for c in key):
            raise APIError("密钥文件应只包含一行有效密钥。")
        self._key = key
        self.timeout = timeout
        self.model = model or os.environ.get("FDSA_MODEL")
        self.opener = urllib.request.build_opener(NoRedirect())

    def request(self, path, payload=None):
        body = None if payload is None else json.dumps(payload).encode()
        req = urllib.request.Request(
            BASE_URL + path, data=body,
            headers={"Authorization": "Bearer " + self._key,
                     "Content-Type": "application/json"},
        )
        try:
            with self.opener.open(req, timeout=self.timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            raise APIError(f"API 请求失败，HTTP {exc.code}；请检查额度、模型或密钥。") from None
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            raise APIError("API 连接、超时或响应解析失败；未自动切换为离线模式。") from None

    def select_model(self):
        if self.model:
            return self.model
        data = self.request("/models")
        ids = {item["id"] for item in data.get("data", []) if "id" in item}
        for candidate in ("qwen-plus", "qwen3.7-plus", "qwen3.5-plus", "qwen-max", "qwen-turbo"):
            if candidate in ids:
                self.model = candidate
                return candidate
        raise APIError("未发现预设文本模型，请通过 --model 指定服务支持的工具调用模型。")

    def tool_call(self, name, parameters, instruction, context, max_tokens=700):
        result = self.request("/chat/completions", {
            "model":self.select_model(),"temperature":0.1,"max_tokens":max_tokens,
            "messages":[{"role":"system","content":instruction},
                        {"role":"user","content":json.dumps(context,ensure_ascii=False)}],
            "tools":[{"type":"function","function":{"name":name,"description":"输出经过约束的航行决策。",
                                                  "parameters":parameters}}],
            "tool_choice":{"type":"function","function":{"name":name}}})
        try:
            calls = result["choices"][0]["message"]["tool_calls"]
            if len(calls) != 1 or calls[0]["function"]["name"] != name:
                raise ValueError()
            value = json.loads(calls[0]["function"]["arguments"])
            if not isinstance(value,dict):
                raise ValueError()
        except (KeyError,IndexError,ValueError,TypeError):
            raise APIError("模型未返回有效的航行工具调用。") from None
        return value,result.get("usage",{})


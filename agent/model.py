# coding=utf-8
# Copyright 2026 The Google Research Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import time
from typing import Optional

import tiktoken
from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_random_exponential

# Optional: vertexai 仅在需要 Gemini 时导入，避免环境未装也能跑
try:
    import vertexai
    from vertexai.preview.generative_models import GenerationConfig, GenerativeModel, HarmCategory, HarmBlockThreshold
    _VERTEX_AVAILABLE = True
except Exception:
    _VERTEX_AVAILABLE = False

# Optional: transformers 仅在 vLLM 模式下需要
try:
    from transformers import AutoTokenizer
    _TRANSFORMERS_AVAILABLE = True
except Exception:
    _TRANSFORMERS_AVAILABLE = False


PROJECT_ID = "YOUR_GCP_PROJECT_ID"
LOCATION = "YOUR_GCP_LOCATION"


def _is_official_openai_base(base_url: str) -> bool:
    """OPENAI_BASE_URL 为空、或指向 api.openai.com 视为官方。"""
    if not base_url:
        return True
    return 'api.openai.com' in base_url.lower()


class Model:
    def __init__(self, model_name):
        self.model_name = model_name
        self.provider = self.get_provider(model_name)
        self.context_limit = self.get_context_limit(model_name)
        # OpenAI 官方
        if self.provider == 'openai':
            self.client = OpenAI()
            try:
                self.tokenizer = tiktoken.encoding_for_model(model_name)
            except Exception:
                self.tokenizer = tiktoken.get_encoding('cl100k_base')
        # Gemini
        elif self.provider == 'google':
            if not _VERTEX_AVAILABLE:
                raise ImportError("vertexai not installed; cannot use Gemini provider.")
            vertexai.init(project=PROJECT_ID, location=LOCATION)
            self.client = GenerativeModel(model_name)
        # OpenAI 兼容代理（DeepSeek / Qwen / 智谱 / SiliconFlow / Together 等）
        elif self.provider == 'openai_compatible':
            base_url = os.environ.get('OPENAI_BASE_URL') or os.environ.get('LLM_BASE_URL')
            api_key = os.environ.get('LLM_API_KEY') or os.environ.get('OPENAI_API_KEY', 'EMPTY')
            self.client = OpenAI(base_url=base_url, api_key=api_key)
            try:
                self.tokenizer = tiktoken.encoding_for_model(model_name)
            except Exception:
                # 第三方模型一般不在 tiktoken 表中，回退到通用 BPE；token 估算偏差不影响最终精度
                self.tokenizer = tiktoken.get_encoding('cl100k_base')
        # vLLM（本地 8000）
        elif self.provider == 'vllm':
            self.client = OpenAI(
                base_url="http://localhost:8000/v1",
                api_key="token-abc123",
            )
            if not _TRANSFORMERS_AVAILABLE:
                raise ImportError("transformers not installed; vLLM provider needs HuggingFace tokenizer.")
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        else:
            raise ValueError(f'Unsupported provider: {self.provider}')

    def get_provider(self, model_name):
        # 显式开关优先
        explicit = os.environ.get('MODEL_PROVIDER', '').strip().lower()
        if explicit in ('openai', 'google', 'openai_compatible', 'vllm'):
            return explicit

        if 'gemini' in model_name:
            return 'google'

        # 用户显式设置了非官方 OPENAI_BASE_URL 即视为 openai 兼容代理
        base_url = os.environ.get('OPENAI_BASE_URL') or os.environ.get('LLM_BASE_URL')
        if base_url and not _is_official_openai_base(base_url):
            return 'openai_compatible'

        if 'gpt' in model_name:
            return 'openai'

        # 兜底：未设 base_url 且不是 gpt/gemini，按 vLLM 处理（保留原行为）
        return 'vllm'

    def get_context_limit(self, model_name):
        if model_name == 'gpt-4-0125-preview' or model_name == 'gpt-4-turbo-2024-04-09' or model_name == 'gpt-4o-mini-2024-07-18':
            return 128000
        elif model_name == 'gpt-3.5-turbo-0125':
            return 16385
        elif model_name == 'gemini-pro' or model_name == 'gemini-ultra':
            return 32000
        elif model_name == 'gemini-1.5-pro-preview-0409' or model_name == 'gemini-1.5-flash':
            return 128000
        elif 'Mistral-Nemo' in model_name:
            return 128000
        # DeepSeek 系列已知 64k；其它未知模型走 env，再不行默认 32k
        elif 'deepseek' in model_name.lower():
            try:
                return int(os.environ.get('MODEL_CONTEXT_LIMIT', '64000'))
            except Exception:
                return 64000
        else:
            try:
                return int(os.environ.get('MODEL_CONTEXT_LIMIT', '32000'))
            except Exception:
                return 32000

    def query(self, prompt, **kwargs):
        if not prompt:
            return 'Contents must not be empty.'
        if self.provider in ('openai', 'openai_compatible', 'vllm'):
            return self.query_openai(prompt, **kwargs)
        elif self.provider == "google":
            return self.query_gemini(prompt, **kwargs)
        else:
            raise ValueError(f'Unsupported provider: {self.provider}')

    @retry(wait=wait_random_exponential(min=1, max=60), stop=stop_after_attempt(10))
    def query_gemini_with_retry(self, prompt, generation_config):
        safety_config = {
            HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_NONE,
            HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_NONE,
            HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_NONE,
            HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_NONE,
        }
        response = self.client.generate_content(prompt, generation_config=generation_config, safety_settings=safety_config)
        try:
            response_text = response.text
        except Exception as e:
            response_text = str(e)
        return response_text

    def query_gemini(self, prompt, rate_limit_per_minute = None, **kwargs):
        generation_config = GenerationConfig(
            stop_sequences=kwargs.get('stop', []),
            temperature=kwargs.get('temperature'),
            top_p=kwargs.get('top_p'),
        )
        if rate_limit_per_minute:
            time.sleep(60 / rate_limit_per_minute)
        return self.query_gemini_with_retry(prompt, generation_config=generation_config)

    @retry(wait=wait_random_exponential(min=1, max=60), stop=stop_after_attempt(3))
    def query_openai_with_retry(self, messages, **kwargs):
        # 允许通过环境变量限制单次请求超时（适合本地 LM Studio 长 prompt 挂起场景）
        timeout = float(os.environ.get('LLM_REQUEST_TIMEOUT', '0') or 0)
        if timeout > 0 and 'timeout' not in kwargs:
            kwargs['timeout'] = timeout
        return self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            **kwargs
        )

    def query_openai(self,
                     prompt,
                     system = None,
                     rate_limit_per_minute = None, **kwargs):
        # Set default system message
        if system is None:
            messages = [{"role": "user", "content": prompt}]
        else:
            messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]

        try:
            response = self.query_openai_with_retry(messages, **kwargs)
        except Exception as e:
            # 超时/连接失败时让 agent 继续而不是整组实验中断
            err = f'[LLM_ERROR] {type(e).__name__}: {str(e)[:200]}'
            print(err)
            return err
        # Sleep to avoid rate limit if rate limit is set
        if rate_limit_per_minute:
            time.sleep(60 / rate_limit_per_minute)
        return response.choices[0].message.content

    @retry(wait=wait_random_exponential(min=1, max=60), stop=stop_after_attempt(10))
    def query_gemini_token_count(self, prompt):
        return self.client.count_tokens(prompt).total_tokens

    def get_token_count(self, prompt):
        if not prompt:
            return 0
        if self.provider in ('openai', 'openai_compatible', 'vllm'):
            return len(self.tokenizer.encode(prompt))
        elif self.provider == "google":
            return self.query_gemini_token_count(prompt)
        else:
            raise ValueError(f'Unsupported provider: {self.provider}')


if __name__ == '__main__':
    def test_model(model_name, prompt):
        print(f'Testing model: {model_name}')
        model = Model(model_name)
        print(f'Provider: {model.provider}, context_limit: {model.context_limit}')
        print(f'Prompt: {prompt}')
        response = model.query(prompt)
        print(f'Response: {response}')
        num_tokens = model.get_token_count(prompt)
        print(f'Number of tokens: {num_tokens}')
    prompt = 'Hello, how are you?'
    # 默认冒烟：仅在设置了 OPENAI_BASE_URL/LLM_BASE_URL 后启用第三方测试
    for model in ['gpt-4o-mini-2024-07-18']:
        try:
            test_model(model, prompt)
        except Exception as e:
            print(f'Skip {model}: {e}')

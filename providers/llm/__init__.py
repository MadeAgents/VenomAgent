# Copyright 2026 OPPO

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from providers.llm.base import BaseEmbeddingClient, BaseLLMClient, LLMProviderError
from providers.llm.deepseek import DeepSeekClient
from providers.llm.factory import (
    create_brain_client_from_env,
    create_embedding_client_from_env,
    create_gate_client_from_env,
    create_llm_client_from_env,
    create_memory_client_from_env,
    create_visual_client_from_env,
)
from providers.llm.schemas import EmbeddingResponse, LLMMessage, LLMResponse

LLMClient = BaseLLMClient

__all__ = [
    "BaseEmbeddingClient",
    "BaseLLMClient",
    "DeepSeekClient",
    "EmbeddingResponse",
    "LLMClient",
    "LLMMessage",
    "LLMProviderError",
    "LLMResponse",
    "create_brain_client_from_env",
    "create_embedding_client_from_env",
    "create_gate_client_from_env",
    "create_llm_client_from_env",
    "create_memory_client_from_env",
    "create_visual_client_from_env",
]

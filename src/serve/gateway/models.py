"""
OpenAI-Compatible Pydantic Data Models
Defines request and response schemas matching the official OpenAI API v1 specification.
"""

from typing import List, Dict, Any, Optional, Union
from pydantic import BaseModel, Field
import time


class ChatMessage(BaseModel):
    role: str = Field(..., description="Role of the author: system, user, assistant, or tool")
    content: str = Field(..., description="The message content")
    name: Optional[str] = None


class ChatCompletionRequest(BaseModel):
    model: str = Field(default="my-llm", description="ID of the model to use")
    messages: List[ChatMessage] = Field(..., description="A list of messages comprising the conversation so far")
    temperature: Optional[float] = Field(default=0.7, ge=0.0, le=2.0)
    top_p: Optional[float] = Field(default=1.0, ge=0.0, le=1.0)
    n: Optional[int] = Field(default=1, ge=1)
    stream: Optional[bool] = Field(default=False, description="If true, stream SSE chunks")
    max_tokens: Optional[int] = Field(default=512, description="Maximum number of tokens to generate")
    presence_penalty: Optional[float] = Field(default=0.0)
    frequency_penalty: Optional[float] = Field(default=0.0)
    user: Optional[str] = None


class UsageInfo(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ChatCompletionResponseChoice(BaseModel):
    index: int = 0
    message: ChatMessage
    finish_reason: Optional[str] = "stop"


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: List[ChatCompletionResponseChoice]
    usage: UsageInfo


class ChatCompletionChunkDelta(BaseModel):
    role: Optional[str] = None
    content: Optional[str] = None


class ChatCompletionChunkChoice(BaseModel):
    index: int = 0
    delta: ChatCompletionChunkDelta
    finish_reason: Optional[str] = None


class ChatCompletionChunk(BaseModel):
    id: str
    object: str = "chat.completion.chunk"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: List[ChatCompletionChunkChoice]


class CompletionRequest(BaseModel):
    model: str = "my-llm"
    prompt: Union[str, List[str]]
    max_tokens: Optional[int] = 256
    temperature: Optional[float] = 0.7
    stream: Optional[bool] = False


class CompletionChoice(BaseModel):
    index: int = 0
    text: str
    finish_reason: Optional[str] = "stop"


class CompletionResponse(BaseModel):
    id: str
    object: str = "text_completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: List[CompletionChoice]
    usage: UsageInfo


class ModelCard(BaseModel):
    id: str
    object: str = "model"
    created: int = 1700000000
    owned_by: str = "organization"


class ModelListResponse(BaseModel):
    object: str = "list"
    data: List[ModelCard]


class FeedbackRequest(BaseModel):
    request_id: str = Field(..., description="ID of the completed chat request")
    prompt: Optional[str] = None
    response: Optional[str] = None
    rating: int = Field(..., description="+1 for helpful/accurate, -1 for inaccurate/bad")
    tags: Optional[List[str]] = Field(default_factory=list)
    comment: Optional[str] = None


class ApiKeyCreateRequest(BaseModel):
    label: str
    tier: str = Field(default="standard", description="standard or premium")
    rate_limit_per_minute: Optional[int] = 60


class HealthResponse(BaseModel):
    status: str
    version: str = "0.1.0"
    gateway: str = "healthy"
    upstream_engine: str = "healthy"
    redis_connected: bool = False
    timestamp: float = Field(default_factory=time.time)

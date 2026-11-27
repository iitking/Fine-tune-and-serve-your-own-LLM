"""
OpenAI-Compatible Pydantic Data Models
Defines request and response schemas matching the official OpenAI API v1 specification.
"""

import time

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: str = Field(..., description="Role of the author: system, user, assistant, or tool")
    content: str = Field(..., description="The message content")
    name: str | None = None


class ChatCompletionRequest(BaseModel):
    model: str = Field(default="my-llm", description="ID of the model to use")
    messages: list[ChatMessage] = Field(..., description="A list of messages comprising the conversation so far")
    temperature: float | None = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float | None = Field(default=1.0, ge=0.0, le=1.0)
    n: int | None = Field(default=1, ge=1)
    stream: bool | None = Field(default=False, description="If true, stream SSE chunks")
    max_tokens: int | None = Field(default=512, description="Maximum number of tokens to generate")
    presence_penalty: float | None = Field(default=0.0)
    frequency_penalty: float | None = Field(default=0.0)
    user: str | None = None


class UsageInfo(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ChatCompletionResponseChoice(BaseModel):
    index: int = 0
    message: ChatMessage
    finish_reason: str | None = "stop"


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: list[ChatCompletionResponseChoice]
    usage: UsageInfo


class ChatCompletionChunkDelta(BaseModel):
    role: str | None = None
    content: str | None = None


class ChatCompletionChunkChoice(BaseModel):
    index: int = 0
    delta: ChatCompletionChunkDelta
    finish_reason: str | None = None


class ChatCompletionChunk(BaseModel):
    id: str
    object: str = "chat.completion.chunk"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: list[ChatCompletionChunkChoice]


class CompletionRequest(BaseModel):
    model: str = "my-llm"
    prompt: str | list[str]
    max_tokens: int | None = 256
    temperature: float | None = 0.7
    stream: bool | None = False


class CompletionChoice(BaseModel):
    index: int = 0
    text: str
    finish_reason: str | None = "stop"


class CompletionResponse(BaseModel):
    id: str
    object: str = "text_completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: list[CompletionChoice]
    usage: UsageInfo


class ModelCard(BaseModel):
    id: str
    object: str = "model"
    created: int = 1700000000
    owned_by: str = "organization"


class ModelListResponse(BaseModel):
    object: str = "list"
    data: list[ModelCard]


class FeedbackRequest(BaseModel):
    request_id: str = Field(..., description="ID of the completed chat request")
    prompt: str | None = None
    response: str | None = None
    rating: int = Field(..., description="+1 for helpful/accurate, -1 for inaccurate/bad")
    tags: list[str] | None = Field(default_factory=list)
    comment: str | None = None


class ApiKeyCreateRequest(BaseModel):
    label: str
    tier: str = Field(default="standard", description="standard or premium")
    rate_limit_per_minute: int | None = 60


class HealthResponse(BaseModel):
    status: str
    version: str = "0.1.0"
    gateway: str = "healthy"
    upstream_engine: str = "healthy"
    redis_connected: bool = False
    timestamp: float = Field(default_factory=time.time)

from pydantic import BaseModel, Field
from typing import Optional

class CodeGenRequest(BaseModel):
    task: str = Field(..., description="Description of the code to generate")
    language: str = Field(..., description="Programming language (e.g., python, javascript)")
    context: Optional[str] = Field("", description="Additional context or requirements")

class AutocompleteRequest(BaseModel):
    language: str = Field(..., description="Programming language")
    code_context: str = Field(..., description="The code written before current line")
    current_line: str = Field(..., description="The current incomplete line")

class ExplainRequest(BaseModel):
    code: str = Field(..., description="Code snippet to explain")
    language: str = Field(..., description="Programming language of the code")

class ImproveRequest(BaseModel):
    code: str = Field(..., description="Code to review and improve")
    language: str = Field(..., description="Programming language of the code")

class CodeGenResponse(BaseModel):
    generated_code: str
    language: str
    task: str

class AutocompleteResponse(BaseModel):
    suggestions: list[str]
    language: str

class ExplainResponse(BaseModel):
    explanation: str
    language: str

class ImproveResponse(BaseModel):
    feedback: str
    language: str

class HealthResponse(BaseModel):
    status: str

class RootResponse(BaseModel):
    message: str
    endpoints: dict[str, str]
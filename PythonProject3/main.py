from fastapi import FastAPI
from dotenv import load_dotenv
from typing import Optional
from fastapi.middleware.cors import CORSMiddleware
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate


from models import (
    CodeGenRequest,
    AutocompleteRequest,
    ExplainRequest,
    ImproveRequest,
    CodeGenResponse,
    AutocompleteResponse,
    ExplainResponse,
    ImproveResponse,
    HealthResponse,
    RootResponse
)

load_dotenv()

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

llm = ChatGroq(model="llama-3.1-8b-instant")

# Code Generation Template
code_gen_template = """
You are a code generator that produces clean, simple code.

Task: {task}
Language: {language}
Context: {context}

Generate ONLY the code with minimal inline comments.
- Keep it simple and concise
- Only essential comments (1-2 lines max)
- No verbose explanations
- No task/context repetition
- Just clean, working code

Format:
```{language}
# Simple comment
code here
```
"""

# Autocomplete Template
autocomplete_template = """
You are a smart code autocomplete assistant.

Programming Language: {language}
Code Context:
{code_context}

Current Line: {current_line}

Provide 3-5 relevant autocomplete suggestions that would logically follow the current line.
Consider:
- Variable names and types in scope
- Common patterns in {language}
- Best practices

Return suggestions as a JSON array of strings, nothing else.
Example: ["suggestion1", "suggestion2", "suggestion3"]
"""

# Code Explanation Template
explain_template = """
You are a concise code explainer.

Code:
{code}

Language: {language}

Provide a brief explanation:
1. What it does (1 sentence)
2. Key parts (2-3 bullet points)
3. One simple example of usage

Keep it short and clear. No unnecessary details.
"""

# Code Improvement Template
improve_template = """
You are a code reviewer focused on teaching best practices.

Code to review:
{code}

Programming Language: {language}

Provide:
1. What the code does well
2. Specific improvements that could be made
3. Why each improvement matters
4. The improved version of the code

Be constructive and educational.
"""

code_gen_prompt = PromptTemplate(
    input_variables=["task", "language", "context"],
    template=code_gen_template
)

autocomplete_prompt = PromptTemplate(
    input_variables=["language", "code_context", "current_line"],
    template=autocomplete_template
)

explain_prompt = PromptTemplate(
    input_variables=["code", "language"],
    template=explain_template
)

improve_prompt = PromptTemplate(
    input_variables=["code", "language"],
    template=improve_template
)


@app.post("/generate-code", response_model=CodeGenResponse)
async def generate_code(data: CodeGenRequest):
    """Generate code based on task description"""
    final_prompt = code_gen_prompt.format(
        task=data.task,
        language=data.language,
        context=data.context
    )
    response = llm.invoke(final_prompt)
    return CodeGenResponse(
        generated_code=response.content,
        language=data.language,
        task=data.task
    )


@app.post("/autocomplete", response_model=AutocompleteResponse)
async def autocomplete(data: AutocompleteRequest):
    """Provide autocomplete suggestions"""
    final_prompt = autocomplete_prompt.format(
        language=data.language,
        code_context=data.code_context,
        current_line=data.current_line
    )
    response = llm.invoke(final_prompt)

    # Try to parse JSON suggestions
    try:
        import json
        suggestions = json.loads(response.content)
    except:
        # Fallback if not proper JSON
        suggestions = [s.strip() for s in response.content.split('\n') if s.strip()]

    return AutocompleteResponse(
        suggestions=suggestions,
        language=data.language
    )


@app.post("/explain-code", response_model=ExplainResponse)
async def explain_code(data: ExplainRequest):
    """Explain code in educational terms"""
    final_prompt = explain_prompt.format(
        code=data.code,
        language=data.language
    )
    response = llm.invoke(final_prompt)
    return ExplainResponse(
        explanation=response.content,
        language=data.language
    )


@app.post("/improve-code", response_model=ImproveResponse)
async def improve_code(data: ImproveRequest):
    """Suggest improvements and best practices"""
    final_prompt = improve_prompt.format(
        code=data.code,
        language=data.language
    )
    response = llm.invoke(final_prompt)
    return ImproveResponse(
        feedback=response.content,
        language=data.language
    )


@app.get("/", response_model=RootResponse)
async def root():
    return RootResponse(
        message="Code Generator Learning API",
        endpoints={
            "/generate-code": "Generate code from description",
            "/autocomplete": "Get code suggestions",
            "/explain-code": "Get code explanations",
            "/improve-code": "Get improvement suggestions"
        }
    )


@app.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse(status="healthy")
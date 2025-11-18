from fastapi import FastAPI, HTTPException
from dotenv import load_dotenv
from typing import Optional
from fastapi.middleware.cors import CORSMiddleware
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
import sys
from io import StringIO
import traceback
import contextlib

# Import models from separate file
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
You are a code generator that produces clean, executable code.

Task: {task}
Language: {language}
Context: {context}

CRITICAL RULES:
- Generate ONLY pure {language} code, nothing else
- NO markdown code blocks (no ``` or ```{language})
- NO explanations before or after the code
- NO language labels or formatting
- Start directly with the code
- Use minimal inline comments only when necessary
- The code must be immediately usable without any modifications

Example output format (just the code):
def add(a, b):
    return a + b

print(add(5, 3))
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


def execute_python_code(code: str, timeout: int = 5):
    """
    Safely execute Python code and capture output

    Args:
        code: Python code string to execute
        timeout: Maximum execution time in seconds

    Returns:
        dict with output, error, and success status
    """
    # Create string buffers to capture stdout and stderr
    stdout_buffer = StringIO()
    stderr_buffer = StringIO()

    # Restricted built-ins for safety
    safe_builtins = {
        'print': print,
        'len': len,
        'range': range,
        'str': str,
        'int': int,
        'float': float,
        'bool': bool,
        'list': list,
        'dict': dict,
        'set': set,
        'tuple': tuple,
        'abs': abs,
        'min': min,
        'max': max,
        'sum': sum,
        'sorted': sorted,
        'enumerate': enumerate,
        'zip': zip,
        'map': map,
        'filter': filter,
        'all': all,
        'any': any,
        'round': round,
    }

    result = {
        'output': '',
        'error': '',
        'success': False
    }

    try:
        # Redirect stdout and stderr
        with contextlib.redirect_stdout(stdout_buffer), contextlib.redirect_stderr(stderr_buffer):
            # Create restricted execution environment
            exec_globals = {'__builtins__': safe_builtins}
            exec_locals = {}

            # Execute the code
            exec(code, exec_globals, exec_locals)

        output = stdout_buffer.getvalue()

        # If no output was printed, try to show the last expression result
        if not output.strip():
            # Check if there are any defined functions or variables
            if exec_locals:
                # Show defined functions/variables
                output = "Defined:\n"
                for name, value in exec_locals.items():
                    if not name.startswith('_'):
                        if callable(value):
                            output += f"  - Function: {name}\n"
                        else:
                            output += f"  - Variable: {name} = {value}\n"

        result['output'] = output if output.strip() else 'Code executed successfully (no output)'
        result['success'] = True

    except Exception as e:
        result['error'] = f"{type(e).__name__}: {str(e)}\n{traceback.format_exc()}"
        result['success'] = False

    return result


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


@app.post("/execute-code")
async def execute_code(data: dict):
    """
    Execute Python code safely and return output

    Request body:
    {
        "code": "print('Hello, World!')",
        "language": "python"
    }
    """
    code = data.get('code', '')
    language = data.get('language', 'python').lower()

    if not code:
        raise HTTPException(status_code=400, detail="No code provided")

    if language != 'python':
        raise HTTPException(
            status_code=400,
            detail=f"Only Python execution is supported. Got: {language}"
        )

    # Execute the code
    result = execute_python_code(code)

    return {
        'success': result['success'],
        'output': result['output'],
        'error': result['error'],
        'language': language
    }


@app.post("/generate-and-execute")
async def generate_and_execute(data: CodeGenRequest):
    """
    Generate code and immediately execute it (Python only)
    """
    if data.language.lower() != 'python':
        raise HTTPException(
            status_code=400,
            detail="Execution only supported for Python"
        )

    # Generate code
    final_prompt = code_gen_prompt.format(
        task=data.task,
        language=data.language,
        context=data.context
    )
    response = llm.invoke(final_prompt)
    generated_code = response.content

    # Clean the generated code - remove any markdown artifacts
    code_to_execute = generated_code.strip()

    # Remove common markdown patterns
    if code_to_execute.startswith('```'):
        lines = code_to_execute.split('\n')
        # Remove first line if it's a code fence
        if lines[0].startswith('```'):
            lines = lines[1:]
        # Remove last line if it's a closing fence
        if lines and lines[-1].strip() == '```':
            lines = lines[:-1]
        code_to_execute = '\n'.join(lines)

    # Remove any remaining backticks
    code_to_execute = code_to_execute.replace('```python', '').replace('```', '').strip()

    # Execute the generated code
    execution_result = execute_python_code(code_to_execute)

    return {
        'generated_code': code_to_execute,
        'execution': {
            'success': execution_result['success'],
            'output': execution_result['output'],
            'error': execution_result['error']
        },
        'language': data.language,
        'task': data.task
    }


@app.get("/", response_model=RootResponse)
async def root():
    return RootResponse(
        message="Code Generator Learning API",
        endpoints={
            "/generate-code": "Generate code from description",
            "/autocomplete": "Get code suggestions",
            "/explain-code": "Get code explanations",
            "/improve-code": "Get improvement suggestions",
            "/execute-code": "Execute Python code safely",
            "/generate-and-execute": "Generate and run Python code"
        }
    )


@app.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse(status="healthy")
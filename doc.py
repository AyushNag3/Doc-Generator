import json
from dotenv import load_dotenv
import os
import requests
from langchain_core.prompts import PromptTemplate
from langchain.llms.base import LLM
from langchain.memory import ConversationBufferMemory
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4

load_dotenv()

class GroqLLM(LLM):
    @property
    def _llm_type(self):
        return "groq"

    def _call(self, prompt: str, stop=None):
        api_key = os.getenv("GROQ_API_KEY")
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}"
        }

        payload = {
            "model": "openai/gpt-oss-120b",
            "messages": [
                {"role": "system", "content": "You are an expert legal assistant specializing in Indian legal documents."},
                {"role": "user", "content": prompt}
            ],
            "max_tokens": 3000,
        }
        if stop:
            payload["stop"] = stop
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=30)
        except Exception as e:
            print("[ERROR] exception during requests.post():", repr(e))

        try:
            resp_json = response.json()
        except Exception:
            resp_json = None

        if response.status_code != 200:
            print("[ERROR] Non-200 response. Raising exception with server body.")
            raise Exception(f"API error {response.status_code}: {response.text}")

        
        text_candidates = []

        if resp_json:
           
            try:
                text_candidates.append(resp_json["choices"][0]["message"]["content"])
            except Exception:
                pass
            
            try:
                text_candidates.append(resp_json["choices"][0]["text"])
            except Exception:
                pass
            
            if isinstance(resp_json.get("text"), str):
                text_candidates.append(resp_json.get("text"))

        if not text_candidates:
            text_candidates.append(response.text)

        for t in text_candidates:
            if isinstance(t, str) and t.strip():
                print("Returning non-empty candidate from model (len={}):".format(len(t.strip())))
                return t
        print("No non-empty text found in response; returning empty string.")
        return ""


document_template = PromptTemplate.from_template(
"""
You are an expert legal assistant specializing in Indian legal documents.
Chat history: {chat_history}

Document Name: {document_name}
Details: {details}

Generate a professional, legally-compliant document with appropriate sections and clauses.
"""
)

memory = ConversationBufferMemory(memory_key="chat_history", return_messages=False)
groq_llm = GroqLLM()
pipeline = document_template | groq_llm

def save_pdf(file_name: str, title: str, content: str):
    c = canvas.Canvas(file_name, pagesize=A4)
    width, height = A4
    c.setTitle(title)
    textobject = c.beginText(40, height - 50)
    textobject.setFont("Times-Roman", 12)
    for line in content.splitlines():
        textobject.textLine(line)
    c.drawText(textobject)
    c.showPage()
    c.save()
    print(f"PDF saved as {file_name}")
def generate_document(document_name: str, details: str) -> str:
    try:
        mem_vars = memory.load_memory_variables({})
    except Exception as e:
        print("[WARN] memory.load_memory_variables() raised:", repr(e))
        mem_vars = {}

    chat_history_value = mem_vars.get("chat_history", "") if isinstance(mem_vars, dict) else ""
    inputs = {
        "document_name": document_name,
        "details": details,
        "chat_history": chat_history_value,
    }
    print("\n Pipeline inputs:")
    print(json.dumps({k: (v if k != "chat_history" else "<chat_history>") for k,v in inputs.items()}, indent=2)[:200])

    try:
        output = pipeline.invoke(inputs)
    except Exception as e:
        print("[ERROR] pipeline.invoke() raised an exception:", repr(e))
        raise

    text = ""
    if isinstance(output, dict):
        for k in ("text", "output", "content", "result"):
            if k in output and isinstance(output[k], str) and output[k].strip():
                text = output[k]
                break
        if not text:
            try:
                text = output["choices"][0]["message"]["content"]
            except Exception:
                pass
            if not text:
                try:
                    text = output["choices"][0]["text"]
                except Exception:
                    pass
    else:
        text = str(output).strip()

    print(" extracted text length:", len(text) if text is not None else 0)
    if text:
        print(" extracted text preview:", text[:100])
    else:
        print("[WARN] extracted text is empty.")
    try:
        memory.save_context({"input": details}, {"output": text})
    except Exception as e:
        print("[WARN] memory.save_context() raised:", repr(e))
    return text


if __name__ == "__main__":
    try:
        print("Indian Legal Document Generator ")
        doc_name = input("Enter the document name (e.g., Residential Rent Agreement): ")
        details = input("Enter the details: ")
        output = generate_document(doc_name, details)

        if output and output.strip():
            print("\nGenerated Template:\n")
            print(output)
            save = input("\nSave result to PDF? (y/N): ").strip().lower()
            if save == "y":
                filename = input("Enter filename (e.g., output.pdf): ").strip() or "output.pdf"
                save_pdf(filename, doc_name, output)
        else:
            print("\nNo content generated. See DEBUG prints above to inspect API response and pipeline output.")
    except Exception as e:
        print("[FATAL] Unhandled exception in __main__:", repr(e))


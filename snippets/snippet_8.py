"""
Episodio 10 — Advanced RAG: Azure OpenAI como nuevo Bedrock.

Este ejemplo muestra la fila 6 de la tabla de portabilidad:
    Bedrock (boto3)  →  Azure OpenAI Service (openai SDK)

El contrato JSON in/out se preserva: el pipeline aguas arriba (retrieval,
reranking, LLMLingua, prompts) no cambia; solo cambia el cliente HTTP.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Protocol

from openai import AzureOpenAI, OpenAIError
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# 1) Configuración — NUNCA hardcodear credenciales en el artículo.
#    Variables esperadas:
#       AZURE_OPENAI_ENDPOINT   -> https://<resource>.openai.azure.com/
#       AZURE_OPENAI_API_KEY    -> key del recurso
#       AZURE_OPENAI_DEPLOYMENT -> nombre del deployment (p.ej. "gpt-4o")
#       AZURE_OPENAI_API_VERSION -> "2024-08-01-preview" o superior
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AzureOpenAIConfig:
    endpoint: str
    api_key: str
    deployment: str
    api_version: str = "2024-08-01-preview"

    @classmethod
    def from_env(cls) -> "AzureOpenAIConfig":
        try:
            return cls(
                endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
                api_key=os.environ["AZURE_OPENAI_API_KEY"],
                deployment=os.environ["AZURE_OPENAI_DEPLOYMENT"],
            )
        except KeyError as missing:
            raise RuntimeError(
                f"Falta variable de entorno obligatoria: {missing}"
            ) from None


def build_client(cfg: AzureOpenAIConfig) -> AzureOpenAI:
    """Construye el cliente AzureOpenAI (sustituto directo del bedrock-runtime)."""
    return AzureOpenAI(
        azure_endpoint=cfg.endpoint,
        api_key=cfg.api_key,
        api_version=cfg.api_version,
    )


# ---------------------------------------------------------------------------
# 2) Contrato del "caja negra" — idéntico al que tenías con Bedrock.
#    Lo importante: el resto del pipeline NO cambia.
# ---------------------------------------------------------------------------

class GenerateRequest(BaseModel):
    """Request que llega al LLM (mismo shape que usabas con invoke_model)."""
    system_prompt: str
    user_prompt: str
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=512, gt=0)
    # Stage = "generation" para la dimensión CloudWatch {Stage, Pipeline, ModelVersion}
    stage: str = "generation"


class GenerateResponse(BaseModel):
    """Respuesta normalizada — compatible con tu evaluador FaithfulnessNLI."""
    text: str
    latency_ms: int
    prompt_tokens: int
    completion_tokens: int
    model_version: str  # p.ej. "gpt-4o-2024-08-06"


# ---------------------------------------------------------------------------
# 3) Puerto (Protocol) — la portabilidad real vive aquí, no en los SDKs.
#    Bedrock, Azure OpenAI, Vertex AI... todos implementan este mismo contrato.
# ---------------------------------------------------------------------------

class LLMBackend(Protocol):
    def generate(self, req: GenerateRequest) -> GenerateResponse: ...


# ---------------------------------------------------------------------------
# 4) Adaptador Azure OpenAI — el corazón del ejemplo.
# ---------------------------------------------------------------------------

class AzureOpenAIBackend:
    def __init__(self, cfg: AzureOpenAIConfig) -> None:
        self._cfg = cfg
        self._client = build_client(cfg)

    def generate(self, req: GenerateRequest) -> GenerateResponse:
        t0 = time.perf_counter()
        try:
            completion = self._client.chat.completions.create(
                model=self._cfg.deployment,   # en Azure: nombre del DEPLOYMENT
                messages=[
                    {"role": "system", "content": req.system_prompt},
                    {"role": "user", "content": req.user_prompt},
                ],
                temperature=req.temperature,
                max_tokens=req.max_tokens,
                # Opcionales útiles para RAG avanzado:
                # response_format={"type": "json_object"},  # forzar JSON estructurado
                # seed=42,                                  # reproducibilidad
            )
        except OpenAIError as exc:
            # Mapea a tu jerarquía de errores del pipeline RAG
            raise RuntimeError(f"Azure OpenAI call failed: {exc}") from exc

        latency_ms = int((time.perf_counter() - t0) * 1000)
        choice = completion.choices[0]
        usage = completion.usage

        return GenerateResponse(
            text=choice.message.content or "",
            latency_ms=latency_ms,
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            model_version=completion.model,
        )


# ---------------------------------------------------------------------------
# 5) Punto de integración RAG — el retrieval previo no se entera del cambio.
# ---------------------------------------------------------------------------

def build_rag_prompt(question: str, retrieved_chunks: list[str]) -> GenerateRequest:
    """Compone el prompt final con el contexto recuperado.

    `retrieved_chunks` sale de Azure AI Search (antes OpenSearch) — mismo formato
    que ya consumías; el generador ni lo nota.
    """
    context_block = "\n\n---\n\n".join(retrieved_chunks)
    system = (
        "Eres un asistente RAG. Respondes SOLO con el contexto provisto. "
        "Si la respuesta no está en el contexto, di 'No encontrado'."
    )
    user = (
        f"Contexto:\n{context_block}\n\n"
        f"Pregunta: {question}\n\n"
        f"Respuesta (cita el chunk entre corchetes si aplica):"
    )
    return GenerateRequest(system_prompt=system, user_prompt=user)


# ---------------------------------------------------------------------------
# 6) Demo de uso — autocontenida (no requiere Azure real para LEER el ejemplo).
# ---------------------------------------------------------------------------

def main() -> None:
    cfg = AzureOpenAIConfig.from_env()
    backend: LLMBackend = AzureOpenAIBackend(cfg)

    chunks = [
        "[doc-1] La trinidad del curso: FaithfulnessNLI, LatencyMs, Recall@k.",
        "[doc-2] Alarmas: p5 FaithfulnessNLI<0.7, p95 LatencyMs LLMLingua>250ms.",
    ]
    req = build_rag_prompt("¿Cuál es el umbral p5 de FaithfulnessNLI?", chunks)

    resp = backend.generate(req)

    # Estas métricas alimentan CloudWatch / Azure Monitor con la misma
    # dimensión {Stage, Pipeline, ModelVersion}.
    print(f"model_version={resp.model_version}")
    print(f"latency_ms={resp.latency_ms}  (alarma p95 LLMLingua>250ms NO aplica aquí)")
    print(f"tokens in/out={resp.prompt_tokens}/{resp.completion_tokens}")
    print(f"answer={resp.text!r}")


if __name__ == "__main__":
    main()
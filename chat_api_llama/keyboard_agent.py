# chat_api_llama/keyboard_agent.py
import os

# sem isto o litellm vai à internet buscar a tabela de custos ao importar
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

from smolagents import LiteLLMModel, tool

OLLAMA_MODEL = "ollama/qwen2.5-coder:3b"
MAX_TOKENS = 1500
REQUEST_TIMEOUT = 180

# Modelo instanciado uma vez ao iniciar o servidor
_MODEL = LiteLLMModel(
    model_id=OLLAMA_MODEL,
    api_base="http://localhost:11434",
    max_tokens=MAX_TOKENS,
    temperature=0.0,
    num_ctx=6144,
    timeout=REQUEST_TIMEOUT,
    extra_body={"keep_alive": "1h"},
)


class KeyboardText(str):
    """Texto .tec gerado; truncated fica True se o modelo bateu no limite de tokens."""
    truncated = False


def _was_truncated(response):
    # A rota "ollama/" do litellm devolve sempre finish_reason "stop", por isso
    # a contagem de tokens é o sinal fiável; o finish_reason cobre "ollama_chat/"
    try:
        if response.raw.choices[0].finish_reason == "length":
            return True
    except (AttributeError, IndexError, TypeError):
        pass
    usage = response.token_usage
    return bool(usage and usage.output_tokens >= MAX_TOKENS)


def _text_of(response):
    if isinstance(response.content, list):
        text = response.content[0].get("text", "")
    else:
        text = response.content
    out = KeyboardText(text or "")
    out.truncated = _was_truncated(response)
    return out

SYSTEM_PROMPT = """
You create keyboard files (.tec) for the Eugénio Augmentative and Alternative
Communication (AAC) system from the user's description.
Return ONLY the file content: no explanation, no markdown, no code blocks.

FORMAT
LINHA name
GRUPO name
TECLA TECLA_VAZIA
TECLA TECLA_NORMAL image label value 1 -1 -1

RULES
- Every LINHA is followed by a GRUPO with the same name, and the first key of
  every group is always TECLA TECLA_VAZIA.
- Spaces inside names and texts are written as ;;; (example: Bom;;;dia).
- A word or phrase is ONE key that uses the same text as image, label and value:
  TECLA TECLA_NORMAL água água água 1 -1 -1
  Never split a word into letters (not á, g, u, a). Without a grid, all the words go in one LINHA.
  When the user asks for a number of words or a theme ("30 palavras do dia a dia"),
  write that many different, real, common Portuguese words, one key each.
- Letter keys exist ONLY when the user asks for letters, vogais or the alphabet.
  Image uppercase, label and value lowercase: TECLA TECLA_NORMAL A a a 1 -1 -1
- Digits: TECLA TECLA_NORMAL 5 5 5 1 -1 -1
- Symbols are literal keys: TECLA TECLA_NORMAL @ @ @ 1 -1 -1
- Brackets [ ] { } are literal keys, not actions: TECLA TECLA_NORMAL [ [ [ 1 -1 -1
- Write accented characters directly (ã ç é), never escape sequences.
- Copy every word exactly as the user wrote it, with the same accents:
  avó and avô, pais and país are different keys. Never merge or drop one of them.
- The examples above only show syntax: never copy their letters, digits or words
  unless the user asked for them.
- Generate ONLY what the user asks for: letters (vogais = A E I O U), digits, symbols, words.
  Action keys (space, backspace, enter, arrows, F keys, speech, ...) and
  prediction keys are added by the application: do not generate them.
- Portuguese (Portugal) accents only: á é í ó ú à â ê ô ã õ ç. "til" means the
  keys ã and õ, "agudo" á é í ó ú, "cedilha" ç. Never create a key named "til".
- With rows and columns ("2 linhas e 3 colunas com as palavras ..."), put exactly
  that many words per LINHA, in the order given (LINHA linha;;;1, LINHA linha;;;2).
- Only for a full physical-style keyboard that asks for accent keys, the dead-key
  marks are real keys (label is the diacritic name):
  TECLA TECLA_NORMAL ´ Acento;;;agudo ´ 1 -1 -1
  TECLA TECLA_NORMAL ` Acento;;;grave ` 1 -1 -1
  TECLA TECLA_NORMAL ^ Acento;;;circunflexo ^ 1 -1 -1
  TECLA TECLA_NORMAL ~ Til ~ 1 -1 -1
  For a plain request like "quero acentos" use the composed letters instead.
- If the conversation already has a previous .tec, it is the CURRENT keyboard:
  output every key of it, unchanged, plus what the user now adds. Remove or
  change a key only when the user explicitly asks.
"""


@tool
def generate_keyboard_file(description: str) -> str:
    """Generate a .tec keyboard file for the Eugénio AAC system.

    Args:
        description: Natural language description of the keyboard to create.

    Returns:
        The complete content of the .tec keyboard file.
    """
    from smolagents.models import ChatMessage

    messages = [
        ChatMessage(role="system", content=[{"type": "text", "text": SYSTEM_PROMPT}]),
        ChatMessage(role="user",   content=[{"type": "text", "text": description}]),
    ]

    return _text_of(_MODEL(messages))


def generate_keyboard_with_history(description: str, history: list) -> str:
    """Gera teclado com memória de conversação anterior.

    Args:
        description: Pedido atual do utilizador.
        history: Lista de mensagens anteriores [{role, content}, ...].
                 O content do assistant é o .tec gerado anteriormente.

    Returns:
        Conteúdo do ficheiro .tec gerado.
    """
    from smolagents.models import ChatMessage

    messages = [
        ChatMessage(role="system", content=[{"type": "text", "text": SYSTEM_PROMPT}])
    ]

    # Só o último turno segue para o modelo: o estado atual do teclado já vem
    # na referência, e histórico maior só aumenta o tempo de resposta
    recent = history[-2:]
    while recent and recent[0]["role"] != "user":
        recent = recent[1:]
    for msg in recent:
        messages.append(
            ChatMessage(
                role=msg["role"],
                content=[{"type": "text", "text": msg["content"]}]
            )
        )

    # Adiciona o pedido atual
    messages.append(
        ChatMessage(role="user", content=[{"type": "text", "text": description}])
    )

    return _text_of(_MODEL(messages))
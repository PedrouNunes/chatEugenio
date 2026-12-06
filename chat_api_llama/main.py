import os
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
import re
import time
import io
import json
import unicodedata
import logging
from fastapi import FastAPI
from urllib.parse import quote
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import Response, FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import List
from keyboard_agent import generate_keyboard_with_history, OLLAMA_MODEL, REQUEST_TIMEOUT
import httpx
try:
    from PIL import Image as _PILImage
    _PIL_OK = True
except ImportError:
    _PIL_OK = False

_HTTP = httpx.Client(timeout=8.0)

OFFLINE_MODE = os.environ.get("CHATEUGENIO_OFFLINE") == "1"

# Pasta de teclados do Eugénio. Por omissão fica em %APPDATA%; para outra pasta,
# definir CHATEUGENIO_FOLDER antes de arrancar o servidor
_appdata = os.environ.get("APPDATA") or os.path.join(os.path.expanduser("~"), "AppData", "Roaming")
EUGENIO_FOLDER  = os.environ.get("CHATEUGENIO_FOLDER") or os.path.join(_appdata, "LabSI2-INESC-ID", "Eugénio 3.0")
PICTO_FOLDER    = os.path.join(EUGENIO_FOLDER, "CAT_IMG_pic")

# Cache offline de pictogramas: pasta dentro do próprio projeto (não da pasta
# do Eugénio) com PNGs pré-descarregados para as palavras já mapeadas em
# PICTO_CATEGORIES. Populada por seed_offline_pictos.py, correndo uma vez com
# internet - ver esse ficheiro para mais detalhe. O manifest.json é o índice:
# palavra (já sem acentos, minúscula) -> categoria + lista de {id, file}.
OFFLINE_PICTO_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "offline_pictos")
OFFLINE_MANIFEST_PATH = os.path.join(OFFLINE_PICTO_DIR, "manifest.json")


def load_offline_manifest():
    try:
        with open(OFFLINE_MANIFEST_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


# Carregado uma vez no arranque - se quiseres recarregar depois de correr o
# seed script de novo sem reiniciar o servidor, usa o endpoint /health que
# não depende disto, ou reinicia o uvicorn (--reload já trata disso sozinho).
_OFFLINE_MANIFEST = load_offline_manifest()

# Classificação de pictogramas por categoria — sem depender de nenhuma API
# externa para isso. Chave: nome da categoria (também o nome da subpasta
# dentro de CAT_IMG_pic\). Valor: palavras associadas, já em minúsculas e
# sem acentos (mesma normalização usada no nome do ficheiro, para a
# comparação em classify_pictogram ser direta). Palavra que não aparece em
# nenhuma destas listas cai em "geral". Para adicionar uma categoria nova,
# basta acrescentar outra entrada aqui — não precisa de mexer em mais nada.
PICTO_CATEGORIES = {
    "alimentos": {
        "agua", "sumo", "leite", "cafe", "cha", "sopa", "pao", "arroz", "massa",
        "carne", "frango", "fruta", "maca", "banana", "laranja", "pera", "uva",
        "manga", "kiwi", "melao", "morango", "queijo", "manteiga", "ovo", "bolo",
        "chocolate", "biscoito", "iogurte", "sal", "acucar", "azeite", "legumes",
        "salada", "batata", "cenoura", "tomate", "leite quente",
    },
    "animais": {
        "cao", "gato", "passaro", "peixe", "cavalo", "vaca", "porco", "galinha",
        "pato", "coelho", "rato", "leao", "tigre", "elefante", "urso", "macaco",
        "borboleta", "abelha", "aranha", "cobra", "tartaruga", "sapo", "ovelha",
        "cabra", "burro", "girafa", "zebra", "gatinho",
    },
    "acoes": {
        "comer", "beber", "dormir", "brincar", "correr", "andar", "sentar",
        "levantar", "chorar", "rir", "ajudar", "ler", "escrever", "pintar",
        "cantar", "dancar", "saltar", "nadar", "jogar", "estudar", "trabalhar",
        "lavar", "vestir", "abrir", "fechar", "olhar", "ouvir", "falar",
    },
    "emocoes": {
        "feliz", "triste", "zangado", "cansado", "assustado", "calmo",
        "surpreso", "nervoso", "contente", "aborrecido", "envergonhado",
        "orgulhoso", "preocupado",
    },
    "corpo": {
        "cabeca", "olhos", "olho", "nariz", "boca", "orelhas", "orelha", "maos",
        "mao", "pes", "pe", "bracos", "braco", "pernas", "perna", "barriga",
        "dentes", "dente", "cabelo", "costas", "dedos", "dedo",
    },
    "familia": {
        "mae", "pai", "irmao", "irma", "avo", "tio", "tia", "primo", "prima",
        "bebe", "filho", "filha", "familia", "papa", "mama",
    },
    "social": {
        "ola", "adeus", "sim", "nao", "obrigado", "obrigada", "por favor",
        "desculpa", "ajuda", "bom dia", "boa tarde", "boa noite", "ate logo",
    },
    "roupa": {
        "camisola", "calcas", "sapatos", "sapato", "casaco", "chapeu", "meias",
        "meia", "vestido", "saia", "camisa", "cachecol", "luvas",
    },
    "casa": {
        "casa", "quarto", "cozinha", "sala", "cama", "mesa", "cadeira", "porta",
        "janela", "banheira", "chuveiro", "sofa", "televisao",
    },
    "escola": {
        "escola", "professor", "professora", "livro", "caderno", "lapis",
        "borracha", "mochila", "colega", "regua", "tesoura", "cola",
    },
    "transportes": {
        "carro", "autocarro", "comboio", "aviao", "bicicleta", "mota", "barco",
        "metro", "taxi",
    },
    "tempo": {
        "sol", "chuva", "vento", "nuvem", "neve", "frio", "calor", "hoje",
        "amanha", "ontem", "manha", "tarde", "noite",
    },
    "brinquedos": {
        "bola", "boneca", "carrinho", "puzzle", "jogo", "brinquedo", "peluche",
    },
}

app = FastAPI(title="Eugénio — Teclado AAC (Offline)")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# O chat abre-se por duplo clique no .html (origem "null") ou por
# http://localhost:8000/. Com CHATEUGENIO_STRICT_ORIGIN=1 só a segunda é aceite
_ORIGINS = ["http://localhost:8000", "http://127.0.0.1:8000"]
if os.environ.get("CHATEUGENIO_STRICT_ORIGIN") != "1":
    _ORIGINS.append("null")

app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])
app.add_middleware(
    CORSMiddleware,
    allow_origins=_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Elapsed-Seconds", "X-Truncated"],
)


@app.get("/", include_in_schema=False)
def chat_page():
    return FileResponse(os.path.join(BASE_DIR, "chat.html"), media_type="text/html")


if os.path.isdir(os.path.join(BASE_DIR, "Logo")):
    app.mount("/Logo", StaticFiles(directory=os.path.join(BASE_DIR, "Logo")), name="logo")


class HistoryMessage(BaseModel):
    role: str
    content: str


class KeyboardRequest(BaseModel):
    description: str
    reference_keyboard: str = ""
    history: List[HistoryMessage] = []


class SaveRequest(BaseModel):
    content: str
    name: str
    overwrite: bool = False


class PictogramSaveRequest(BaseModel):
    word: str
    pic_id: int
    force: bool = False


# aspas curvas, travessões e reticências não existem em latin-1
_TYPO_MAP = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-", "\u2026": "..."})


def fix_encoding(text):
    # O modelo às vezes gera \xe7 ou \xc3\xa7 como texto em vez do caracter real.
    # Aqui converte essas sequências de volta para os caracteres correctos.
    def fix_utf8_seq(m):
        hex_vals = re.findall(r'[0-9a-fA-F]{2}', m.group(0))
        try:
            return bytes.fromhex(''.join(hex_vals)).decode('utf-8')
        except Exception:
            return m.group(0)

    def fix_single(m):
        try:
            return bytes.fromhex(m.group(1)).decode('latin1')
        except Exception:
            return m.group(0)

    text = re.sub(r'(?:\\x[0-9a-fA-F]{2}){2,}', fix_utf8_seq, text)
    text = re.sub(r'\\x([0-9a-fA-F]{2})', fix_single, text)
    text = text.replace('\uFFFD', '')
    text = text.translate(_TYPO_MAP)
    text = unicodedata.normalize('NFC', text)
    return text


def non_latin1(text):
    return sorted({c for c in text if ord(c) > 255})


def to_latin1(text):
    try:
        return text.encode("latin1")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text.encode("latin1", errors="replace")


def name_sort_key(name):
    # ordem alfabética sem ligar a maiúsculas nem acentos, e 2 antes de 10
    folded = ascii_fold(name)
    return [int(p) if p.isdigit() else p for p in re.split(r'(\d+)', folded)]


def ascii_fold(text):
    # Minúsculas e sem acentos - usada tanto para o nome do ficheiro como
    # para a classificação por categoria, para as duas ficarem consistentes.
    norm = unicodedata.normalize('NFKD', text)
    return norm.encode('ascii', 'ignore').decode().lower().strip()


def classify_pictogram(word):
    """Classifica a palavra numa categoria fixa (nome da subpasta em
    CAT_IMG_pic\\), sem depender de nenhuma API externa. Palavra que não
    bate com nenhuma categoria conhecida cai em 'geral'."""
    ascii_word = ascii_fold(word)
    for category, words in PICTO_CATEGORIES.items():
        if ascii_word in words:
            return category
    return "geral"


def rank_by_exact_word(items, word):
    target = unicodedata.normalize('NFC', word).strip().lower()

    def exact(item):
        for kw in item.get("keywords") or []:
            text = kw.get("keyword") if isinstance(kw, dict) else None
            if text and unicodedata.normalize('NFC', text).strip().lower() == target:
                return True
        return False

    return sorted(items, key=lambda item: 0 if exact(item) else 1)


def offline_lookup(word):
    """Procura a palavra no cache offline (manifest.json). Devolve
    {"category": ..., "options": [{"id":, "file":}, ...]} ou None se a
    palavra não foi pré-descarregada pelo seed_offline_pictos.py."""
    exact = unicodedata.normalize('NFC', word).strip().lower()
    return _OFFLINE_MANIFEST.get(exact) or _OFFLINE_MANIFEST.get(ascii_fold(word))


log = logging.getLogger("chateugenio")


def ollama_error_text(exc):
    name = OLLAMA_MODEL.split("/", 1)[-1]
    raw = f"{type(exc).__name__} {exc}".lower()
    if "timeout" in raw or "timed out" in raw:
        return f"O Ollama demorou mais de {REQUEST_TIMEOUT} segundos a responder. Tenta um pedido mais curto."
    if "not found" in raw and "model" in raw:
        return f'O modelo "{name}" não está instalado no Ollama. Corre "ollama pull {name}".'
    if any(t in raw for t in ("connect", "refused", "unreachable", "10061", "apiconnection")):
        return "Não consegui ligar ao Ollama. Abre o Ollama e tenta de novo."
    return f"O Ollama devolveu um erro: {str(exc)[:200]}"


@app.post("/keyboard")
def create_keyboard(req: KeyboardRequest):
    start = time.time()

    history = [{"role": m.role, "content": m.content} for m in req.history]

    if req.reference_keyboard and not history:
        history = [
            {"role": "user",      "content": "Aqui está um teclado de referência - continua a editar a partir dele conforme os próximos pedidos."},
            {"role": "assistant", "content": req.reference_keyboard},
        ]
    elif req.reference_keyboard:
        # reference_keyboard reflete o estado mais atual do preview (com
        # eventuais edições manuais do utilizador), que tem prioridade sobre
        # o que já estava no fim do histórico - mas ACRESCENTAR um novo turno
        # "assistant" aqui, quando o histórico já termina em "assistant"
        # (o caso normal: reabrir um teclado, ou qualquer segunda mensagem
        # em diante de uma conversa), criava dois turnos "assistant" seguidos
        # sem nenhum "user" no meio. Estrutura de conversa inválida - a
        # maioria dos modelos de chat espera alternância estrita
        # user/assistant/user/assistant, e um modelo pequeno pode reagir de
        # forma imprevisível a isto (confirmado em dois casos reais opostos:
        # ignorar por completo o pedido novo, ou esquecer todo o conteúdo
        # anterior). Corrigido substituindo o conteúdo do último turno
        # assistant em vez de duplicar; só acrescenta um novo turno se por
        # algum motivo o histórico não terminar em "assistant".
        if history and history[-1]["role"] == "assistant":
            history[-1]["content"] = req.reference_keyboard
        else:
            history.append({"role": "assistant", "content": req.reference_keyboard})

    try:
        tec_content = generate_keyboard_with_history(req.description, history)
    except Exception as e:
        log.exception("Falha ao gerar o teclado")
        return JSONResponse(status_code=503, content={"ok": False, "error": ollama_error_text(e)})

    truncated = getattr(tec_content, "truncated", False)
    tec_content = fix_encoding(tec_content)
    if truncated:
        # a última linha pode ter ficado a meio
        tec_content = tec_content.rsplit("\n", 1)[0]
    elapsed = round(time.time() - start, 2)

    return Response(
        content=to_latin1(tec_content),
        media_type="text/plain; charset=latin1",
        headers={
            "Content-Disposition": "attachment; filename=teclado.tec",
            "X-Elapsed-Seconds": str(elapsed),
            "X-Truncated": "1" if truncated else "0",
        }
    )


@app.post("/save_keyboard")
def save_keyboard(req: SaveRequest):
    try:
        if not os.path.isdir(EUGENIO_FOLDER):
            return {"ok": False, "error": f"Pasta não encontrada: {EUGENIO_FOLDER}"}

        safe_name = "".join(c for c in req.name if c not in r'\/:*?"<>|').strip()
        if safe_name.lower().endswith(".tec"):
            safe_name = safe_name[:-4].strip()
        safe_name = safe_name or "teclado"
        filepath = os.path.join(EUGENIO_FOLDER, safe_name + ".tec")
        content = fix_encoding(req.content)

        bad = non_latin1(content)
        if bad:
            return {"ok": False, "error": "O Eugénio só aceita caracteres latin-1. Remove ou troca no teclado: " + " ".join(bad[:10])}

        has_keys = any(
            line.startswith("TECLA ") and not line.startswith("TECLA TECLA_VAZIA")
            for line in content.splitlines()
        )
        if not has_keys:
            return {"ok": False, "error": "O teclado está vazio, não há nada para guardar."}

        if os.path.exists(filepath) and not req.overwrite:
            return {"ok": False, "exists": True, "name": safe_name + ".tec", "error": "Já existe um teclado com este nome."}

        with open(filepath, "wb") as f:
            f.write(to_latin1(content))

        return {"ok": True, "path": filepath, "name": safe_name + ".tec"}

    except Exception as e:
        return {"ok": False, "error": str(e)}


@app.get("/list_keyboards")
def list_keyboards():
    try:
        if not os.path.isdir(EUGENIO_FOLDER):
            return {"ok": False, "files": []}
        files = [f for f in os.listdir(EUGENIO_FOLDER) if f.endswith(".tec")]
        return {"ok": True, "files": sorted(files, key=name_sort_key)}
    except Exception:
        return {"ok": False, "files": []}


@app.get("/load_keyboard")
def load_keyboard(name: str):
    """Lê o conteúdo de um .tec já guardado na pasta do Eugénio, para reabrir
    no preview e continuar a editar. Mesma sanitização de nome do
    /save_keyboard - sem barras, sem sair da pasta do Eugénio."""
    try:
        safe_name = "".join(c for c in name if c not in r'\/:*?"<>|').strip()
        if not safe_name.endswith(".tec"):
            return {"ok": False, "error": "Nome de ficheiro inválido"}

        filepath = os.path.join(EUGENIO_FOLDER, safe_name)
        if not os.path.isfile(filepath):
            return {"ok": False, "error": "Ficheiro não encontrado"}

        # Foi guardado como latin1 (ver to_latin1 em /save_keyboard) - lido
        # de volta com o mesmo encoding reconstrói o texto original.
        with open(filepath, "rb") as f:
            raw = f.read()
        content = raw.decode("latin1")

        return {"ok": True, "content": content, "name": safe_name}
    except Exception as e:
        return {"ok": False, "error": str(e)}


@app.get("/pictogram")
def get_pictogram(q: str):
    # Tenta sempre o ARASAAC primeiro - mais opções e mais atual. O cache
    # offline só entra em jogo se isto falhar (sem internet, ARASAAC fora, etc).
    try:
        if OFFLINE_MODE:
            raise RuntimeError
        res = _HTTP.get(f"https://api.arasaac.org/v1/pictograms/pt/search/{quote(q, safe='')}", timeout=6.0)
        data = res.json()
        if data and isinstance(data, list) and data:
            pic_id = rank_by_exact_word(data, q)[0]["_id"]
            return {"id": pic_id, "url": f"https://static.arasaac.org/pictograms/{pic_id}/{pic_id}_300.png", "offline": False}
    except Exception:
        pass

    cached = offline_lookup(q)
    if cached and cached["options"]:
        opt = cached["options"][0]
        return {
            "id": opt["id"],
            "url": f"http://localhost:8000/offline_picto_image/{cached['category']}/{opt['file']}",
            "offline": True,
        }
    return {"id": None, "url": None}


@app.get("/pictogram_search")
def search_pictograms(q: str, limit: int = 12):
    """Devolve várias correspondências do ARASAAC para a palavra, não só a
    primeira - usado no seletor de pictogramas alternativos do preview.
    Sem internet (ou com o ARASAAC em baixo), cai no cache offline das
    palavras já pré-descarregadas por seed_offline_pictos.py."""
    try:
        if OFFLINE_MODE:
            raise RuntimeError
        res = _HTTP.get(f"https://api.arasaac.org/v1/pictograms/pt/search/{quote(q, safe='')}", timeout=6.0)
        data = res.json()
        if data and isinstance(data, list) and data:
            results = []
            for item in rank_by_exact_word(data, q)[:limit]:
                pic_id = item.get("_id")
                if pic_id is None:
                    continue
                results.append({
                    "id": pic_id,
                    "url": f"https://static.arasaac.org/pictograms/{pic_id}/{pic_id}_300.png",
                })
            if results:
                return {"ok": True, "results": results, "offline": False}
    except Exception:
        pass

    cached = offline_lookup(q)
    if cached and cached["options"]:
        results = [
            {"id": o["id"], "url": f"http://localhost:8000/offline_picto_image/{cached['category']}/{o['file']}"}
            for o in cached["options"][:limit]
        ]
        return {"ok": True, "results": results, "offline": True}
    return {"ok": True, "results": []}


@app.get("/offline_picto_image/{category}/{filename}")
def get_offline_picto_image(category: str, filename: str):
    """Serve os PNGs do cache offline (populados por seed_offline_pictos.py).
    Sanitiza os dois parâmetros porque vêm da URL - evita sair da pasta
    offline_pictos por path traversal."""
    safe_category = re.sub(r'[^a-z0-9_]', '', category)
    safe_filename = re.sub(r'[^a-zA-Z0-9_.]', '', filename)
    path = os.path.join(OFFLINE_PICTO_DIR, safe_category, safe_filename)
    if not os.path.isfile(path):
        return Response(status_code=404)
    return FileResponse(path, media_type="image/png")


@app.post("/save_pictogram")
def save_pictogram(req: PictogramSaveRequest):
    """Descarrega o pictograma ARASAAC, converte para BMP e guarda em
    CAT_IMG_pic\\<categoria>\\ dentro da pasta do Eugénio.

    Com force=True sobrescreve o ficheiro já existente em vez de reaproveitar
    o cache - usado para trocar a imagem de uma tecla que já tem pictograma,
    sem nunca criar um ficheiro novo nem duplicar.

    Sem internet, tenta o cache offline (seed_offline_pictos.py) para a
    mesma palavra antes de desistir.
    """
    if not _PIL_OK:
        return {"ok": False, "error": "Pillow não instalado — corre: pip install Pillow"}
    try:
        category = classify_pictogram(req.word)
        category_folder = os.path.join(PICTO_FOLDER, category)
        # Cria a pasta da categoria só se ainda não existir - se já existir
        # (por já ter outro pictograma lá dentro), reaproveita-a tal e qual,
        # nunca cria uma pasta nova ou duplicada para a mesma categoria.
        os.makedirs(category_folder, exist_ok=True)

        # Nome de ficheiro seguro a partir da palavra (sem acentos, lowercase)
        ascii_word = ascii_fold(req.word)
        safe = re.sub(r'[^a-z0-9]', '_', ascii_word).strip('_') or f"picto_{req.pic_id}"
        filename = f"{safe}_{req.pic_id}.bmp"
        filepath = os.path.join(category_folder, filename)
        relpath = f"{category}\\{filename}"

        # Se já existe e não é para forçar, devolve sem re-descarregar
        if os.path.isfile(filepath) and not req.force:
            return {"ok": True, "filename": filename, "category": category, "relpath": relpath, "cached": True}

        png_bytes = None
        used_offline = False

        # Tenta o ARASAAC primeiro
        try:
            if OFFLINE_MODE:
                raise RuntimeError
            url = f"https://static.arasaac.org/pictograms/{req.pic_id}/{req.pic_id}_300.png"
            png_res = _HTTP.get(url, timeout=12.0)
            if png_res.status_code == 200:
                png_bytes = png_res.content
        except Exception:
            pass

        # Sem internet (ou falhou) - tenta o cache offline da mesma palavra.
        # Se o pic_id pedido não foi pré-descarregado, usa a primeira opção
        # em cache mesmo assim (melhor uma imagem plausível do que nenhuma).
        if png_bytes is None:
            cached = offline_lookup(req.word)
            if cached and cached["options"]:
                match = next((o for o in cached["options"] if o["id"] == req.pic_id), cached["options"][0])
                cached_path = os.path.join(OFFLINE_PICTO_DIR, cached["category"], match["file"])
                if os.path.isfile(cached_path):
                    with open(cached_path, "rb") as f:
                        png_bytes = f.read()
                    used_offline = True

        if png_bytes is None:
            return {"ok": False, "error": "Sem internet e sem cache offline para esta palavra"}

        # Converte PNG → BMP (sem canal alpha — BMP não suporta transparência)
        img = _PILImage.open(io.BytesIO(png_bytes)).convert("RGB")
        bmp_buf = io.BytesIO()
        img.save(bmp_buf, format="BMP")

        # Mesmo ficheiro sempre que a palavra é a mesma - com force=True isto
        # sobrescreve o conteúdo anterior em vez de criar um novo
        with open(filepath, "wb") as f:
            f.write(bmp_buf.getvalue())

        return {"ok": True, "filename": filename, "category": category, "relpath": relpath, "cached": False, "offline": used_offline}
    except Exception as e:
        return {"ok": False, "error": str(e)}


@app.get("/saved_picto_image/{filepath:path}")
def get_saved_picto_image(filepath: str):
    """Serve um .bmp já guardado dentro de CAT_IMG_pic\\, na pasta do Eugénio -
    usado só para pré-visualizar no preview quando se reabre um teclado
    guardado (o .tec guarda o caminho do ficheiro, não a URL do ARASAAC).

    filepath aceita os dois formatos que já existiram no projeto:
    "categoria/ficheiro.bmp" (atual, com subpasta por categoria) ou só
    "ficheiro.bmp" (mais antigo, de antes da organização por categoria,
    ficheiro direto dentro de CAT_IMG_pic\\ sem subpasta nenhuma).

    Também aceita "CAT_IMG_<galeria>/ficheiro.bmp", o formato das galerias
    criadas diretamente no Eugénio, que ficam ao lado de CAT_IMG_pic.

    Sanitiza cada segmento do caminho contra path traversal - nunca sai de
    PICTO_FOLDER (ou da pasta da galeria pedida), independentemente de
    quantos níveis o caminho pedido tiver.
    """
    segments = [s for s in filepath.split('/') if s not in ('', '.')]
    if not segments or not segments[-1].lower().endswith('.bmp'):
        return Response(status_code=404)
    safe_segments = [re.sub(r'[^\w.\- ()]', '', s) for s in segments]
    if any(not s.strip('.- ') for s in safe_segments):
        return Response(status_code=403)
    if len(safe_segments) > 1 and safe_segments[0].upper().startswith('CAT_IMG_'):
        base = os.path.realpath(os.path.join(EUGENIO_FOLDER, safe_segments[0]))
        safe_segments = safe_segments[1:]
    else:
        base = os.path.realpath(PICTO_FOLDER)
    path = os.path.realpath(os.path.join(base, *safe_segments))
    try:
        inside = os.path.commonpath([base, path]) == base
    except ValueError:
        inside = False
    if not inside:
        return Response(status_code=403)
    if not os.path.isfile(path):
        return Response(status_code=404)
    return FileResponse(path, media_type="image/bmp")


@app.get("/health")
def health():
    try:
        ollama_up = _HTTP.get("http://localhost:11434/api/tags", timeout=3.0).status_code == 200
    except Exception:
        ollama_up = False
    return {
        "status": "ok",
        "backend": "Ollama (offline)",
        "model": OLLAMA_MODEL.split("/", 1)[-1],
        "ollama": ollama_up,
        "offline_mode": OFFLINE_MODE,
        "pillow": _PIL_OK,
        "offline_pictos_cached": len(_OFFLINE_MANIFEST),
    }
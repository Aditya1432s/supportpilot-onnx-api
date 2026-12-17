
import os
import re
import hmac
import logging
from pathlib import Path
from contextlib import asynccontextmanager

import numpy as np
import onnxruntime as ort
import psycopg2

from tokenizers import Tokenizer
from pgvector import Vector
from pgvector.psycopg2 import register_vector

from fastapi import FastAPI, HTTPException, Header
from pydantic import BaseModel, Field


# Configuration
BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "model.onnx"
TOKENIZER_PATH = BASE_DIR / "tokenizer.json"

DATABASE_URL = os.getenv("DATABASE_URL")
API_KEY = os.getenv("API_KEY")

MAX_DISTANCE = 0.60

logger = logging.getLogger("supportpilot")
logging.basicConfig(level=logging.INFO)

# Runtime objects
session = None
tokenizer = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global session, tokenizer

    logger.info("Loading ONNX embedding model...")

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

    session = ort.InferenceSession(
        str(MODEL_PATH),
        sess_options=options,
        providers=["CPUExecutionProvider"]
    )

    tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
    tokenizer.enable_truncation(max_length=256)

    logger.info("ONNX embedding model loaded successfully")

    yield

    session = None
    tokenizer = None


app = FastAPI(
    title="SupportPilot ONNX API",
    lifespan=lifespan
)


class RetrieveRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)


def classify_pre_retrieval(message):
    text = re.sub(r"\s+", " ", message.lower().strip())

    negative_human_patterns = [
        r"\b(don't|do not|dont)\s+(need|want)\s+(a\s+)?human\b",
        r"\b(don't|do not|dont)\s+(need|want)\s+to\s+(speak|talk|connect)\s+(to|with)\s+(a\s+)?(human|person|agent|representative)\b",
        r"\bno\s+human\s+(agent|support)\b"
    ]

    if any(re.search(p, text) for p in negative_human_patterns):
        return {
            "action": "clarify",
            "reason": "human_support_not_requested",
            "message": "Thanks for clarifying. What would you like help with?"
        }

    negative_guarantee_patterns = [
        r"\b(don't|do not|dont)\s+(promise|guarantee)\b",
        r"\bno\s+delivery\s+guarantee\b"
    ]

    if any(re.search(p, text) for p in negative_guarantee_patterns):
        return {
            "action": "clarify",
            "reason": "delivery_guarantee_not_requested",
            "message": "Could you clarify what information you need about your delivery?"
        }

    human_patterns = [
        r"\b(speak|talk|connect)\s+(to|with)\s+(a\s+)?human\b",
        r"\b(live|real)\s+(person|agent|representative)\b",
        r"\bhuman\s+(agent|support|representative)\b"
    ]

    if any(re.search(p, text) for p in human_patterns):
        return {
            "action": "escalate",
            "reason": "explicit_human_request",
            "message": "I'll pass your request to a human support representative."
        }

    guarantee_patterns = [
        r"\bguarantee\b.*\b(delivery|arriv|reach)\b",
        r"\b(exactly|definitely)\b.*\b(deliver|arrive)\b",
        r"\bpromise\b.*\b(delivery|arriv)\b"
    ]

    if any(re.search(p, text) for p in guarantee_patterns):
        return {
            "action": "verify",
            "reason": "delivery_commitment_requires_verification",
            "message": "I can't confirm a delivery guarantee without verified order information."
        }

    complete_order_patterns = [
        r"\b(received|got)\s+(my\s+)?(complete|entire|full)\s+order\b",
        r"\ball\s+(my\s+)?items\s+(have\s+)?arrived\b"
    ]

    if any(re.search(p, text) for p in complete_order_patterns):
        return {
            "action": "respond",
            "reason": "complete_order_confirmed",
            "message": "Thanks for confirming that you received your complete order. Is there anything else I can help you with?"
        }

    unclear_patterns = [
        r"^(hi|hello|hey|thanks|thank you|ok|okay)[.! ]*$",
        r"^help[.! ]*$"
    ]

    if any(re.search(p, text) for p in unclear_patterns):
        return {
            "action": "clarify",
            "reason": "unclear_customer_request",
            "message": "Hello! How can I help you with your order today?"
        }

    return {
        "action": "retrieve",
        "reason": "passed_pre_retrieval_checks",
        "message": None
    }

def classify_delivery_intent(message):
    text = re.sub(r"\s+", " ", message.lower().strip())

    ambiguous_patterns = [
        r"\b(everything|all items|all products)\b.*\bmissing\b",
        r"\b(package|parcel|box)\b.*\b(empty|nothing inside)\b",
        r"\b(package|parcel)\b.*\b(arrived|received)\b.*\bempty\b",
        r"\b(received|got)\b.*\b(empty|nothing inside)\b.*\b(package|parcel|box)\b",
        r"\b(received|got)\s+(an?\s+)?(incomplete|partially filled)\s+(package|parcel|box)\b",
        r"\b(package|parcel|box)\b.*\b(incomplete|partially filled)\b"
    ]

    if any(re.search(p, text) for p in ambiguous_patterns):
        return {
            "intent": None,
            "reason": "ambiguous_missing_contents_requires_clarification"
        }

    partial_patterns = [
        r"\b(missing|missed out on)\b.*\b(item|items|product|products)\b",
        r"\b(received|got)\b.*\b(part of|only)\b.*\b(order|package|delivery)\b",
        r"\b(order|package|parcel)\b.*\b(incomplete|missing items)\b",
        r"\b(one|some|two|three)\b.*\b(items|products)\b.*\b(missing|not included)\b",
        r"\b(package|parcel)\b.*\b(arrived|received)\b.*\b(not contain|missing)\b",
        r"\b(order|package|parcel)\b.*\b(arrived|received)\b.*\b(item|items|product|products)\b.*\bmissing\b",
        r"\b(one|two|three|four|\d+)\b.*\b(item|items|product|products)\b.*\b(out of|from)\b.*\b(two|three|four|five|\d+)\b",
        r"\b(one|two|three|four|five|\d+)\b\s+out of\s+\b(two|three|four|five|\d+)\b\s+\b(items|products)\b",
        r"\b(one|a|an)\b.*\b(item|product)\b.*\b(from my order|from the order)\b.*\bmissing\b"
    ]

    if any(re.search(p, text) for p in partial_patterns):
        return {
            "intent": "partial_delivery",
            "reason": "received_package_with_missing_items"
        }

    missed_patterns = [
        r"\b(missed|failed)\b.*\b(delivery|delivery attempt)\b",
        r"\b(delivery|delivery attempt)\b.*\b(missed|failed)\b",
        r"\b(delivery person|courier|driver)\b.*\b(could not|couldn't|unable to|did not|didn't)\b.*\b(deliver|reach)\b",
        r"\b(attempted delivery|delivery attempt)\b",
        r"\bi missed my delivery\b",
        r"\bmissed the delivery person\b"
    ]

    digital_content_patterns = [
        r"\b(webinar|recording|video|podcast|livestream|live stream|online course|digital content|download|email|document)\b",
        r"\b(recording|video|webinar|content)\b.*\b(delivery|delivered)\b"
    ]

    is_digital_content = any(
        re.search(p, text) for p in digital_content_patterns
    )

    physical_shipment_context = any(
        re.search(p, text) for p in [
            r"\b(order|package|parcel|courier|delivery person|driver|shipment|tracking number)\b",
            r"\b(my delivery|the delivery|delivery attempt)\b"
        ]
    )

    if (
        any(re.search(p, text) for p in missed_patterns)
        and not is_digital_content
        and physical_shipment_context
    ):
        return {
            "intent": "missed_delivery",
            "reason": "unsuccessful_delivery_attempt"
        }

    # Tracking requests take priority over negated delay statements.
    tracking_before_negation_patterns = [
        r"\b(where is|where's)\b.*\b(order|package|parcel|shipment|delivery)\b",
        r"\b(track|tracking)\b.*\b(order|package|parcel|shipment)\b",
        r"\b(order|package|parcel|shipment)\b.*\b(status|shipped|dispatched|tracking)\b",
        r"\b(check|know)\b.*\b(where|status)\b.*\b(order|package|shipment|parcel)\b"
    ]

    if any(re.search(p, text) for p in tracking_before_negation_patterns):
        return {
            "intent": "track_order",
            "reason": "order_tracking_or_shipment_status"
        }

    delay_negation_patterns = [
        r"\bnot\s+(delayed|late|overdue)\b",
        r"\bno\s+longer\s+(delayed|late|overdue)\b",
        r"\b(isn't|is not|aren't|are not|wasn't|was not)\s+(delayed|late|overdue)\b"
    ]

    if any(re.search(p, text) for p in delay_negation_patterns):
        return {
            "intent": None,
            "reason": "delivery_delay_negated"
        }

    delay_patterns = [
        r"\b(delayed|delay|late|overdue)\b",
        r"\b(not arrived|hasn't arrived|has not arrived)\b",
        r"\b(still waiting for)\b.*\b(order|package|parcel|delivery)\b",
        r"\b(taking too long)\b"
    ]

    if any(re.search(p, text) for p in delay_patterns):
        return {
            "intent": "delivery_delay",
            "reason": "delivery_delay_reported"
        }

    tracking_patterns = [
        r"\b(where is|where's)\b.*\b(order|package|parcel|shipment|delivery)\b",
        r"\b(track|tracking)\b.*\b(order|package|parcel|shipment)\b",
        r"\b(order|package|parcel|shipment)\b.*\b(status|shipped|dispatched|tracking)\b",
        r"\b(shipment|delivery)\b.*\b(update|status|progress)\b",
        r"\b(what is happening|what's happening)\b.*\b(shipment|order|package|parcel)\b",
        r"\b(check|know)\b.*\b(where|status)\b.*\b(order|package|shipment|parcel)\b",
        r"\b(left the warehouse|left warehouse|shipped from warehouse)\b"
    ]

    if any(re.search(p, text) for p in tracking_patterns):
        return {
            "intent": "track_order",
            "reason": "order_tracking_or_shipment_status"
        }

    return {
        "intent": None,
        "reason": "no_clear_delivery_intent"
    }


def generate_embedding(message):
    if session is None or tokenizer is None:
        raise RuntimeError("ONNX model is not loaded")

    encoded = tokenizer.encode(message)

    features = {
        "input_ids": np.array(
            [encoded.ids], dtype=np.int64
        ),
        "attention_mask": np.array(
            [encoded.attention_mask], dtype=np.int64
        ),
        "token_type_ids": np.array(
            [encoded.type_ids], dtype=np.int64
        )
    }

    accepted_inputs = {
        item.name for item in session.get_inputs()
    }

    feed = {
        key: value
        for key, value in features.items()
        if key in accepted_inputs
    }

    outputs = session.run(None, feed)
    hidden_states = outputs[0]

    mask = feed["attention_mask"][..., None].astype(np.float32)

    embedding = (
        (hidden_states * mask).sum(axis=1)
        / np.maximum(mask.sum(axis=1), 1e-9)
    )

    embedding /= np.maximum(
        np.linalg.norm(embedding, axis=1, keepdims=True),
        1e-12
    )

    return embedding[0].astype(np.float32).tolist()


def retrieve_safe_response(message):

    # 1. Original pre-retrieval safety checks
    precheck = classify_pre_retrieval(message)

    if precheck["action"] != "retrieve":
        return {
            "action": precheck["action"],
            "reason": precheck["reason"],
            "response": precheck["message"],
            "intent": None,
            "distance": None
        }

    # 2. Original delivery intent routing
    delivery_result = classify_delivery_intent(message)

    routed_intent = delivery_result["intent"]
    routing_reason = delivery_result["reason"]

    # 3. Negated delivery delay protection
    if routing_reason == "delivery_delay_negated":
        return {
            "action": "clarify",
            "reason": routing_reason,
            "response": (
                "Thanks for clarifying. What would you like "
                "help with regarding your order?"
            ),
            "intent": None,
            "distance": None
        }

    # 4. Ambiguous package protection
    if routing_reason == "ambiguous_missing_contents_requires_clarification":
        return {
            "action": "clarify",
            "reason": routing_reason,
            "response": (
                "Could you clarify whether your package arrived empty "
                "or whether some items from your order were missing?"
            ),
            "intent": None,
            "distance": None
        }

    # 5. ONNX embedding only for semantic fallback
    query_vector = None

    if routed_intent is None:
        query_vector = generate_embedding(message)

    if not DATABASE_URL:
        raise RuntimeError("Database configuration is missing")

    # 6. Connect to Neon
    conn = psycopg2.connect(DATABASE_URL)

    try:
        register_vector(conn)

        with conn.cursor() as cur:

            # 7. Exact lookup for rule-based delivery intents
            if routed_intent is not None:

                cur.execute("""
                    SELECT id, intent, response, guardrails
                    FROM supportpilot_responses
                    WHERE intent = %s
                    LIMIT 1;
                """, (routed_intent,))

                result = cur.fetchone()

                if result is None:
                    return {
                        "action": "clarify",
                        "reason": "routed_template_not_found",
                        "response": (
                            "Could you provide a little more detail "
                            "so I can understand your issue?"
                        ),
                        "intent": None,
                        "distance": None
                    }

                template_id, intent, response, guardrails = result

                return {
                    "action": "respond",
                    "reason": "rule_based_intent_routing",
                    "response": response,
                    "intent": intent,
                    "template_id": template_id,
                    "guardrails": guardrails,
                    "distance": None,
                    "routing_reason": routing_reason
                }

            # 8. Semantic vector search
            cur.execute("""
                SELECT id, intent, response, guardrails,
                       embedding <=> %s AS distance
                FROM supportpilot_responses
                WHERE embedding IS NOT NULL
                ORDER BY embedding <=> %s
                LIMIT 1;
            """, (
                Vector(query_vector),
                Vector(query_vector)
            ))

            result = cur.fetchone()

    finally:
        conn.close()

    # 9. Handle missing results
    if result is None:
        return {
            "action": "clarify",
            "reason": "no_template_found",
            "response": "Could you explain your issue in more detail?",
            "intent": None,
            "distance": None
        }

    template_id, intent, response, guardrails, distance = result
    distance = float(distance)

    # 10. Original confidence threshold
    if distance > MAX_DISTANCE:
        return {
            "action": "clarify",
            "reason": "low_retrieval_confidence",
            "response": (
                "Could you provide more details so I can "
                "understand your issue?"
            ),
            "intent": None,
            "distance": distance
        }

    # 11. Return safe template
    return {
        "action": "respond",
        "reason": "safe_template_retrieved",
        "response": response,
        "intent": intent,
        "template_id": template_id,
        "guardrails": guardrails,
        "distance": distance
    }


@app.get("/")
def root():
    return {
        "service": "SupportPilot ONNX API",
        "status": "running"
    }


@app.get("/health")
def health():
    database_connected = False

    if DATABASE_URL:
        try:
            with psycopg2.connect(DATABASE_URL) as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT 1")
                    database_connected = cur.fetchone()[0] == 1
        except Exception:
            logger.exception("Health database check failed")

    return {
        "status": "healthy" if session is not None and database_connected else "degraded",
        "model_loaded": session is not None,
        "embedding_model": "all-MiniLM-L6-v2 ONNX",
        "database_connected": database_connected
    }


@app.post("/retrieve")
def retrieve_message(
    request: RetrieveRequest,
    api_key: str = Header(default=None, alias="X-API-Key")
):

    if not API_KEY:
        raise HTTPException(
            status_code=503,
            detail="API authentication is not configured"
        )

    if api_key is None or not hmac.compare_digest(api_key, API_KEY):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key"
        )

    message = request.message.strip()

    if not message:
        raise HTTPException(
            status_code=422,
            detail="Customer message cannot be empty"
        )

    try:
        result = retrieve_safe_response(message)

        logger.info(
            "Retrieval completed: action=%s intent=%s reason=%s",
            result.get("action"),
            result.get("intent"),
            result.get("reason")
        )

        return {
            "success": True,
            "customer_message": message,
            "action": result.get("action"),
            "intent": result.get("intent"),
            "reason": result.get("reason"),
            "response": result.get("response"),
            "template_id": result.get("template_id"),
            "guardrails": result.get("guardrails"),
            "distance": result.get("distance")
        }

    except Exception:
        logger.exception("Retrieval request failed")

        raise HTTPException(
            status_code=503,
            detail="Unable to process the retrieval request"
        )

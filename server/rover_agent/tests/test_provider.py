import asyncio
import json
import time
import unittest

import httpx

from rover_agent.models import (
    ActionRecord,
    CapturedFrame,
    FinishAction,
    MoveAction,
    Observation,
    ObserveAction,
    RoverStatus,
)
from rover_agent.provider import (
    ChatCompletionProvider,
    ProviderHTTPError,
    ProviderResponseError,
    ProviderTimeoutError,
    ProviderTransportError,
)


BASE_URL = "https://model.example/v1/"
OBSERVATION = Observation(
    status=RoverStatus(motors={"left": 0, "right": 0, "emergency_stop": False}),
    frame=CapturedFrame(jpeg=b"\xff\xd8image\xff\xd9", request_started_at=1, received_at=2),
)


def tool_call(name, arguments):
    return {"id": "call_1", "type": "function", "function": {"name": name, "arguments": arguments}}


def completion(*, finish_reason=None, **message):
    choice = {"index": 0, "message": {"role": "assistant", **message}}
    if finish_reason is not None:
        choice["finish_reason"] = finish_reason
    return {"choices": [choice]}


class ProviderTests(unittest.IsolatedAsyncioTestCase):
    def provider(self, handler, *, timeout_s=30, api_key=None):
        client = httpx.AsyncClient(
            transport=httpx.MockTransport(handler), follow_redirects=True,
            auth=("client-user", "client-secret"), cookies={"private": "client-cookie"},
            params={"private": "client-param"},
        )
        self.addAsyncCleanup(client.aclose)
        return ChatCompletionProvider(client, BASE_URL, "vision-model", api_key=api_key, timeout_s=timeout_s)

    async def test_sends_the_jpeg_and_bounded_history_to_the_selected_model(self):
        def handler(request):
            self.assertEqual(request.method, "POST")
            self.assertEqual(str(request.url), "https://model.example/v1/chat/completions")
            self.assertEqual(request.headers["Authorization"], "Bearer configured-secret")
            self.assertNotIn("Cookie", request.headers)
            payload = json.loads(request.content)
            self.assertEqual(payload["model"], "vision-model")
            self.assertIs(payload["stream"], False)
            self.assertEqual({tool["function"]["name"] for tool in payload["tools"]}, {"move", "observe", "finish"})
            user_content = payload["messages"][-1]["content"]
            self.assertEqual(user_content[1], {
                "type": "image_url", "image_url": {"url": "data:image/jpeg;base64,/9hpbWFnZf/Z"},
            })
            context = json.loads(user_content[0]["text"])
            self.assertEqual(context["goal"], "Inspect the desk")
            self.assertEqual(context["status"]["motors"]["left"], 0)
            self.assertEqual([entry["started_at"] for entry in context["history"]], list(range(4, 12)))
            return httpx.Response(200, json=completion(content=None, tool_calls=[
                tool_call("move", '{"linear":0.125,"angular":0,"duration_ms":50}'),
            ]))

        provider = self.provider(handler, api_key="configured-secret")
        history = tuple(ActionRecord(action=ObserveAction(), started_at=i, completed_at=i + 1) for i in range(12))
        self.assertEqual(
            await provider.decide("Inspect the desk", OBSERVATION, history),
            MoveAction(linear=0.125, angular=0, duration_ms=50),
        )

    async def test_accepts_observe_finish_and_text_completions(self):
        cases = (
            (completion(tool_calls=[tool_call("observe", "{}")]), ObserveAction()),
            (completion(tool_calls=[tool_call("finish", '{"message":"Done"}')]), FinishAction(message="Done")),
            (completion(content="  Done  ", tool_calls=[]), FinishAction(message="Done")),
        )
        for response, action in cases:
            with self.subTest(action=action.kind):
                def handler(request):
                    self.assertNotIn("Authorization", request.headers)
                    return httpx.Response(200, json=response)

                self.assertEqual(await self.provider(handler).decide("Inspect", OBSERVATION, ()), action)

    async def test_a_valid_tool_call_takes_precedence_over_companion_text(self):
        response = completion(
            finish_reason="tool_calls", content="I will inspect the desk from a new angle.",
            tool_calls=[tool_call("move", '{"linear":0,"angular":0.125,"duration_ms":50}')],
        )
        provider = self.provider(lambda request: httpx.Response(200, json=response))
        self.assertEqual(
            await provider.decide("Inspect", OBSERVATION, ()),
            MoveAction(linear=0, angular=0.125, duration_ms=50),
        )

    async def test_rejects_a_tool_finish_reason_without_a_call(self):
        for finish_reason in ("tool_calls", "function_call"):
            for fields in ({}, {"tool_calls": []}):
                with self.subTest(finish_reason=finish_reason, fields=fields):
                    response = completion(finish_reason=finish_reason, content="Done", **fields)
                    provider = self.provider(lambda request: httpx.Response(200, json=response))
                    with self.assertRaises(ProviderResponseError):
                        await provider.decide("Inspect", OBSERVATION, ())

    async def test_rejects_ambiguous_malformed_or_unsafe_actions(self):
        cases = {
            "multiple choices": {"choices": [{}, {}]},
            "multiple calls": completion(tool_calls=[tool_call("observe", "{}"), tool_call("observe", "{}")]),
            "unknown tool": completion(
                content="Done", tool_calls=[tool_call("exec", '{"command":"raw-response-secret"}')],
            ),
            "unknown fields": completion(tool_calls=[tool_call("observe", '{"extra":"raw-response-secret"}')]),
            "legacy function call": completion(content="done", function_call={"name": "observe"}),
            "invalid JSON": completion(tool_calls=[tool_call("move", "raw-response-secret")]),
            "array arguments": completion(tool_calls=[tool_call("observe", "[]")]),
            "duplicate argument": completion(tool_calls=[tool_call("observe", '{"x":1,"x":2}')]),
            "bool axis": completion(tool_calls=[tool_call("move", '{"linear":true,"angular":0,"duration_ms":10}')]),
            "bool duration": completion(tool_calls=[tool_call("move", '{"linear":0,"angular":0,"duration_ms":true}')]),
            "nonfinite axis": completion(tool_calls=[tool_call("move", '{"linear":1e999,"angular":0,"duration_ms":10}')]),
            "nonfinite JSON constant": completion(tool_calls=[tool_call("move", '{"linear":NaN,"angular":0,"duration_ms":10}')]),
            "invalid normalized axis": completion(tool_calls=[tool_call("move", '{"linear":2,"angular":0,"duration_ms":10}')]),
            "invalid duration": completion(tool_calls=[tool_call("move", '{"linear":0,"angular":0,"duration_ms":3001}')]),
            "empty finish message": completion(tool_calls=[tool_call("finish", '{"message":"  "}')]),
            "empty text": completion(content="  "),
            "non-string text": completion(content=[{"text": "done"}]),
            "invalid tool_calls type": completion(content="done", tool_calls={}),
            "provider error envelope": {"error": {"message": "raw-response-secret"}, **completion(content="Done")},
        }
        for description, payload in cases.items():
            with self.subTest(description=description):
                provider = self.provider(lambda request: httpx.Response(200, json=payload), api_key="configured-secret")
                with self.assertRaises(ProviderResponseError) as caught:
                    await provider.decide("Inspect", OBSERVATION, ())
                self.assertNotIn("raw-response-secret", str(caught.exception))
                self.assertNotIn("configured-secret", str(caught.exception))

    async def test_rejects_bad_json_and_oversized_responses(self):
        for response in (
            b"not JSON. raw-response-secret",
            b"x" * (64 * 1024 + 1),
            b'{"choices":[],"choices":[{"message":{"content":"Done"}}]}',
        ):
            with self.subTest(size=len(response)):
                provider = self.provider(lambda request: httpx.Response(200, content=response))
                with self.assertRaises(ProviderResponseError) as caught:
                    await provider.decide("Inspect", OBSERVATION, ())
                self.assertNotIn("raw-response-secret", str(caught.exception))

    async def test_redacts_http_and_transport_failures_without_following_redirects(self):
        requests = []

        def redirect(request):
            requests.append(request)
            return httpx.Response(307, headers={"Location": "https://redirect.example/?secret=raw-response-secret"})

        provider = self.provider(redirect, api_key="configured-secret")
        with self.assertRaises(ProviderHTTPError) as caught:
            await provider.decide("Inspect", OBSERVATION, ())
        self.assertEqual(caught.exception.status_code, 307)
        self.assertEqual(len(requests), 1)
        self.assertNotIn("secret", str(caught.exception))

        def transport_error(request):
            raise httpx.ConnectError("raw-response-secret", request=request)

        with self.assertRaises(ProviderTransportError) as caught:
            await self.provider(transport_error).decide("Inspect", OBSERVATION, ())
        self.assertNotIn("raw-response-secret", str(caught.exception))

    async def test_bounds_total_response_read_duration(self):
        entered = asyncio.Event()
        closed = asyncio.Event()

        class SlowStream(httpx.AsyncByteStream):
            async def __aiter__(self):
                entered.set()
                await asyncio.Event().wait()
                yield b""

            async def aclose(self):
                closed.set()

        provider = self.provider(lambda request: httpx.Response(200, stream=SlowStream()), timeout_s=0.02)
        with self.assertRaises(ProviderTimeoutError):
            await asyncio.wait_for(provider.decide("Inspect", OBSERVATION, ()), timeout=1)
        self.assertTrue(entered.is_set())
        self.assertTrue(closed.is_set())

    async def test_discards_response_that_completes_after_the_deadline(self):
        def late_response(request):
            time.sleep(0.03)
            return httpx.Response(200, json=completion(content="Done"))

        provider = self.provider(late_response, timeout_s=0.01)
        with self.assertRaises(ProviderTimeoutError):
            await provider.decide("Inspect", OBSERVATION, ())

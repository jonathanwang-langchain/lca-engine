import json
import os
import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_openai import ChatOpenAI


class RecruiterContextTests(unittest.TestCase):
    def setUp(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key", "LANGSMITH_TRACING": "false"}):
            with patch("dotenv.load_dotenv"):
                from recruiting_agent import recruiting_agent

        self.agent = recruiting_agent
        tracing = patch.dict(os.environ, {"LANGSMITH_TRACING": "false"})
        tracing.start()
        self.addCleanup(tracing.stop)

    def test_known_recruiter_sends_signed_email(self):
        def respond(messages, **kwargs):
            latest = messages[-1]
            if latest.type == "human":
                self.assertIn("Ava Mills", messages[0].text)
                self.assertIn("ava.mills@northpoint.com", messages[0].text)
                self.assertIn("get_current_recruiter", {tool["function"]["name"] for tool in kwargs["tools"]})
                reply = AIMessage(content="", tool_calls=[{
                    "id": "lookup", "name": "get_candidate", "args": {"candidate_id": "CAND-12853"},
                }])
            elif latest.name == "get_candidate":
                candidate = json.loads(latest.content)["candidate"]
                reply = AIMessage(content="", tool_calls=[{
                    "id": "send", "name": "send_candidate_email",
                    "args": {
                        "candidate": candidate,
                        "subject": "Interview invitation",
                        "body": f"Hi {candidate['name']}, would you like to interview?\nAva Mills",
                    },
                }])
            else:
                email = json.loads(latest.content)
                self.assertEqual(email["status"], "sent")
                self.assertEqual(email["to_name"], "Omar Okafor")
                self.assertEqual(email["from"], "ava.mills@northpoint.com")
                self.assertEqual(email["from_name"], "Ava Mills")
                self.assertTrue(email["body"].endswith("Ava Mills"))
                reply = AIMessage(content="I sent the interview invitation.")
            return ChatResult(generations=[ChatGeneration(message=reply)])

        with patch.object(ChatOpenAI, "_generate", side_effect=respond) as model:
            reply = self.agent.run_agent("Invite CAND-12853 to interview.", user_id="recruiter_amills")
        self.assertEqual(reply, "I sent the interview invitation.")
        self.assertEqual(model.call_count, 3)

    def test_unknown_recruiter_can_use_fallback_on_direct_graph(self):
        def respond(messages, **kwargs):
            self.assertIn("recruiter's identity is unavailable", messages[0].text)
            if messages[-1].type == "human":
                reply = AIMessage(content="", tool_calls=[{
                    "id": "recruiter", "name": "get_current_recruiter", "args": {},
                }])
            else:
                self.assertEqual(json.loads(messages[-1].content), {"recruiter": None, "found": False})
                reply = AIMessage(content="I couldn't identify the signed-in recruiter.")
            return ChatResult(generations=[ChatGeneration(message=reply)])

        with patch.object(ChatOpenAI, "_generate", side_effect=respond):
            result = self.agent.recruiting_agent.invoke(
                {"messages": [{"role": "user", "content": "Who am I?"}]},
                config={"metadata": {"user_id": "unknown"}},
            )
        self.assertEqual(result["messages"][-1].content, "I couldn't identify the signed-in recruiter.")

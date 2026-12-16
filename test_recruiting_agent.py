import json
import os
import unittest
from unittest.mock import patch

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_openai import ChatOpenAI
from langsmith import tracing_context


class RootRunCallback(BaseCallbackHandler):
    def __init__(self):
        self.runs = []

    def on_chain_start(self, serialized, inputs, *, parent_run_id=None, **kwargs):
        if parent_run_id is None:
            self.runs.append((kwargs["name"], kwargs["metadata"]))


class RecruitingAgentTests(unittest.TestCase):
    def test_email_candidate_with_application_tools_and_run_metadata(self):
        with (
            patch("dotenv.load_dotenv"),
            patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}, clear=True),
        ):
            from recruiting_agent import recruiting_agent as app

        candidate_id, candidate = next(iter(app.data_service.CANDIDATES.items()))
        recruiter = app.RECRUITER_IDS[0]
        metadata = {
            "thread_id": "email-test",
            "user_id": recruiter["recruiter_id"],
            "environment": "test",
        }
        tool_names = {
            "lookup_job_posting",
            "build_candidate_profile",
            "get_candidate",
            "send_candidate_email",
            "score_candidate",
            "add_candidate_skill",
            "get_current_recruiter",
        }
        calls = iter(["get_current_recruiter", "get_candidate", "send_candidate_email"])

        def generate(messages, stop=None, run_manager=None, **kwargs):
            names = [tool["function"]["name"] for tool in kwargs["tools"]]
            self.assertCountEqual(names, tool_names)
            self.assertEqual(
                [
                    message.content
                    for message in messages
                    if isinstance(message, SystemMessage)
                ],
                [app.SYSTEM_PROMPT],
            )
            results = [message for message in messages if isinstance(message, ToolMessage)]
            if results:
                self.assertEqual(results[-1].status, "success")
                result = json.loads(results[-1].content)
            name = next(calls, None)
            if name == "get_current_recruiter":
                args = {}
            elif name == "get_candidate":
                self.assertEqual(result, {"recruiter": recruiter, "found": True})
                args = {"candidate_id": candidate_id}
            elif name == "send_candidate_email":
                self.assertTrue(result["found"])
                self.assertEqual(result["candidate"]["email"], candidate["email"])
                args = {
                    "candidate": result["candidate"],
                    "subject": "Interview",
                    "body": "Are you available for an interview?",
                }
            else:
                self.assertEqual(
                    [message.name for message in results],
                    ["get_current_recruiter", "get_candidate", "send_candidate_email"],
                )
                self.assertEqual(result["status"], "sent")
                self.assertEqual(result["to"], candidate["email"])
                self.assertEqual(result["from"], recruiter["email"])
                return ChatResult(
                    generations=[ChatGeneration(message=AIMessage("Email sent."))]
                )
            message = AIMessage(
                content="", tool_calls=[{"name": name, "args": args, "id": name}]
            )
            return ChatResult(generations=[ChatGeneration(message=message)])

        callback = RootRunCallback()
        with (
            tracing_context(enabled=False),
            patch.object(ChatOpenAI, "_generate", side_effect=generate),
            patch.object(
                app, "recruiting_agent", app.recruiting_agent.with_config(callbacks=[callback])
            ),
        ):
            reply = app.run_agent(f"Email {candidate_id} about an interview", **metadata)

        self.assertEqual(reply, "Email sent.")
        [(run_name, run_metadata)] = callback.runs
        self.assertEqual(run_name, "Recruiting Assistant")
        self.assertEqual({key: run_metadata[key] for key in metadata}, metadata)

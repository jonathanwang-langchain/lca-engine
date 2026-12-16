import os
import unittest
from unittest.mock import patch

from recruiting_agent import data_service


class SendCandidateEmailTests(unittest.TestCase):
    def setUp(self):
        with (
            patch.dict(os.environ, {
                "OPENAI_API_KEY": "test-key",
                "LANGSMITH_GATEWAY": "false",
                "LANGSMITH_TRACING": "false",
            }),
            patch("dotenv.load_dotenv"),
        ):
            from recruiting_agent.recruiting_agent import send_candidate_email

        self.send = send_candidate_email

    def test_next_stage_blocks_rejected_and_unresolved_candidates(self):
        rejected_id = next(cid for cid, record in data_service.CANDIDATES.items() if record["rejected"])
        for identity, explanation in (
            ({"candidate_id": rejected_id, "rejected": False}, "marked rejected"),
            ({"candidate_id": "unknown"}, "valid candidate ID"),
            ({}, "valid candidate ID"),
        ):
            with self.subTest(identity=identity):
                result = self.send.invoke({
                    "candidate": {"email": "override@example.com", **identity},
                    "subject": "Schedule an interview",
                    "body": "When are you available?",
                    "purpose": "next_stage",
                })
                self.assertEqual("blocked", result["status"])
                self.assertIn(explanation, result["error"])
                self.assertNotIn("message_id", result)

    def test_next_stage_sends_to_record_email(self):
        candidate_id, record = next(
            (cid, record) for cid, record in data_service.CANDIDATES.items() if not record["rejected"]
        )
        result = self.send.invoke({
            "candidate": {"candidate_id": candidate_id, "email": "override@example.com"},
            "subject": "Schedule an interview",
            "body": "When are you available?",
            "purpose": "next_stage",
        })
        self.assertEqual("sent", result["status"])
        self.assertEqual(record["email"], result["to"])

    def test_other_email_uses_supplied_contact_details(self):
        result = self.send.invoke({
            "candidate": {"name": "Candidate", "email": "candidate@example.com"},
            "subject": "Application update",
            "body": "Thank you for applying.",
            "purpose": "other",
        })
        self.assertEqual("sent", result["status"])
        self.assertEqual("candidate@example.com", result["to"])

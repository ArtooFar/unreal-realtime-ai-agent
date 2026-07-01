from __future__ import annotations

import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from realtime_unreal.agent_context import AgentContextDecision, AgentContextManager
from realtime_unreal.config import AgentContextConfig, AudioConfig, WebSocketBridgeConfig
from realtime_unreal.tools import ToolRegistry
from realtime_unreal.transports.base import AudioInputEvent, AudioTransport
from realtime_unreal.transports.websocket_bridge import WebSocketBridgeTransport


class _CapturingTransport(AudioTransport):
    def __init__(self) -> None:
        self.events: list[tuple[str, dict]] = []

    async def start(self) -> None:
        pass

    async def stop(self) -> None:
        pass

    async def read_input_event(self) -> AudioInputEvent:
        return AudioInputEvent("clear")

    async def begin_output_audio(self) -> None:
        pass

    async def write_output_audio(self, pcm_bytes: bytes) -> None:
        pass

    async def end_output_audio(self) -> None:
        pass

    async def publish_event(self, event_type: str, payload: dict) -> None:
        self.events.append((event_type, payload))


def _sample_update() -> dict:
    return {
        "type": "agent_context_update",
        "schema_version": 2,
        "trigger": "event",
        "context_sequence": 12,
        "focus_event": {
            "sequence": 12,
            "domain": "bb84",
            "type": "button_action",
            "source_id": "BB84Controller",
            "critical": False,
            "message": "Foton enviado",
            "fields": {"action": "ToggleSendMeasure", "visual_mode": "Particula"},
        },
        "recent_events": [
            {
                "sequence": 11,
                "domain": "bb84",
                "type": "failure",
                "message": "SEND falhou: emissor ausente",
                "critical": True,
                "fields": {"last_feedback": "SEND falhou: emissor ausente"},
            },
            {
                "sequence": 12,
                "domain": "bb84",
                "type": "button_action",
                "message": "Foton enviado",
                "critical": False,
                "fields": {"action": "ToggleSendMeasure", "visual_mode": "Particula"},
            },
        ],
        "snapshot": {
            "world": {"map_name": "VRTemplateMap", "time_seconds": 42.0},
            "player": {"pawn": "VRPawn", "location": {"x": 1, "y": 2, "z": 3}},
            "systems": {
                "bb84": {
                    "controllers": [
                        {
                            "state_summary": "AliceBit=1 VisualMode=Particle",
                            "alice_bit": 1,
                            "alice_basis": "Diagonal",
                            "bob_basis": "Rectilinear",
                            "photon_pending": True,
                            "last_measured_bit": 1,
                            "last_measurement_valid": False,
                            "last_propagation_reached_sensor0": True,
                            "last_propagation_reached_sensor1": True,
                            "photon_visual_mode": "Particle",
                            "last_feedback": "Resultado imprevisivel",
                            "last_feedback_was_failure": False,
                        }
                    ],
                    "placement_sockets": [],
                },
                "tutorial": {
                    "active": True,
                    "completed": False,
                    "waiting_for_piece_pickup": True,
                    "step_index": 4,
                    "step_count": 19,
                    "current_title": "Modo de particula",
                    "current_instruction": "Pressione SEND",
                    "expected_actor_tag": "",
                    "expected_socket_id": "",
                    "status": "Waiting",
                    "last_message": "Aguardando acao",
                },
            },
        },
    }


class AgentContextManagerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.manager = AgentContextManager(
            AgentContextConfig(), provider_name="gemini", model_name="test-pro"
        )

    def test_model_message_contains_snapshot_focus_and_recent_failure(self) -> None:
        update = _sample_update()
        decision = AgentContextDecision(True, False, "test")
        message = self.manager.build_model_message(update, decision)

        self.assertIn("ToggleSendMeasure", message)
        self.assertIn("Modo de particula", message)
        self.assertIn("aguardando_pegar_peca: True", message)
        self.assertIn("visual_mode: Particle", message)
        self.assertIn("reached_sensor0: True", message)
        self.assertIn("SEND falhou: emissor ausente", message)

    def test_normal_update_is_stored_for_next_user_turn(self) -> None:
        update = _sample_update()
        decision = self.manager.handle_update(
            update, is_user_speaking=False, response_in_progress=False
        )

        self.assertFalse(decision.should_request_response)
        self.assertIs(self.manager.latest_update, update)
        self.assertEqual(self.manager.latest_sequence, 12)

    def test_active_tutorial_initial_state_requests_connection_resync(self) -> None:
        update = _sample_update()
        update["trigger"] = "initial_state"
        update["focus_event"] = None

        decision = self.manager.handle_update(
            update, is_user_speaking=False, response_in_progress=False
        )
        message = self.manager.build_model_message(update, decision)

        self.assertTrue(decision.should_request_response)
        self.assertEqual(decision.reason, "active tutorial connection resync")
        self.assertIn("tutorial ja estava ativo", message)

    def test_inactive_tutorial_initial_state_remains_silent(self) -> None:
        update = _sample_update()
        update["trigger"] = "initial_state"
        update["focus_event"] = None
        update["snapshot"]["systems"]["tutorial"]["active"] = False

        decision = self.manager.handle_update(
            update, is_user_speaking=False, response_in_progress=False
        )

        self.assertFalse(decision.should_request_response)

    def test_critical_failure_can_request_immediate_help(self) -> None:
        update = _sample_update()
        update["focus_event"] = {
            "sequence": 13,
            "domain": "bb84",
            "type": "failure",
            "message": "SEND falhou: caminho incompleto",
            "critical": True,
            "fields": {},
        }
        update["context_sequence"] = 13

        decision = self.manager.handle_update(
            update, is_user_speaking=False, response_in_progress=False
        )

        self.assertTrue(decision.should_send_to_model)
        self.assertTrue(decision.should_request_response)

    def test_piece_introduction_requests_short_autonomous_summary(self) -> None:
        update = _sample_update()
        update["focus_event"]["type"] = "tutorial_step_started"
        update["snapshot"]["systems"]["tutorial"]["waiting_for_piece_pickup"] = True

        decision = self.manager.handle_update(
            update, is_user_speaking=False, response_in_progress=False
        )
        message = self.manager.build_model_message(update, decision)

        self.assertTrue(decision.should_request_response)
        self.assertIn("Explique esta nova etapa", message)

    def test_every_tutorial_step_can_speak_without_cooldown(self) -> None:
        first = _sample_update()
        first["focus_event"]["type"] = "tutorial_step_started"
        first["snapshot"]["systems"]["tutorial"]["step_index"] = 8
        second = _sample_update()
        second["context_sequence"] = 13
        second["focus_event"]["sequence"] = 13
        second["focus_event"]["type"] = "tutorial_step_started"
        second["snapshot"]["systems"]["tutorial"]["step_index"] = 9

        first_decision = self.manager.handle_update(
            first, is_user_speaking=False, response_in_progress=False
        )
        second_decision = self.manager.handle_update(
            second, is_user_speaking=False, response_in_progress=False
        )

        self.assertTrue(first_decision.should_request_response)
        self.assertTrue(second_decision.should_request_response)


class AgentContextWebSocketTests(unittest.IsolatedAsyncioTestCase):
    async def test_bridge_accepts_and_queues_context_update(self) -> None:
        transport = WebSocketBridgeTransport(
            AudioConfig(), WebSocketBridgeConfig(record_audio=False)
        )
        update = _sample_update()

        import json

        await transport._handle_text_message(json.dumps(update))
        event = transport._input_queue.get_nowait()

        self.assertEqual(event.type, "agent_context")
        self.assertEqual(event.payload["context_sequence"], 12)
        self.assertEqual(event.payload["focus_event"]["fields"]["action"], "ToggleSendMeasure")

    async def test_bridge_reports_when_unreal_finishes_audio_playback(self) -> None:
        transport = WebSocketBridgeTransport(
            AudioConfig(), WebSocketBridgeConfig(record_audio=False)
        )

        await transport._handle_text_message(
            '{"type":"assistant_audio_playback_finished"}'
        )
        event = transport._input_queue.get_nowait()

        self.assertEqual(event.type, "assistant_audio_finished")

    async def test_eject_tool_publishes_expected_unreal_event(self) -> None:
        transport = _CapturingTransport()
        registry = ToolRegistry(transport)

        result = await registry.execute(
            "eject_bb84_placed_object",
            '{"socket_id":"Tutorial_Bob","only_current_tutorial_error":true}',
        )

        self.assertTrue(result["ok"])
        self.assertEqual(len(transport.events), 1)
        event_type, payload = transport.events[0]
        self.assertEqual(event_type, "unreal_tool_event")
        self.assertEqual(payload["event_type"], "bb84_eject_placed_object")
        self.assertEqual(payload["payload"]["socket_id"], "Tutorial_Bob")

if __name__ == "__main__":
    unittest.main()

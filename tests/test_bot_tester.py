import json
import logging
from unittest.mock import MagicMock, Mock, mock_open, patch

import pytest
import requests
from pydantic import ValidationError

from bot_tester import (
    ApiConfig,
    BotTestResult,
    BotTestResultRecord,
    BotTestResultsReport,
    BotTestResultStatus,
    Config,
    LanaguageCode,
    Scenario,
    calc_report_html,
    calc_view_urls,
    create_new_case,
    format_conversation,
    get_case_conversation,
    is_completed,
    last_assistant_message,
    load_config,
    make_url_base,
    poll_until_user_turn,
    publish_report_to_s3,
    run_scenario,
    safe_run_scenario,
    send_user_message,
)

_logger = logging.getLogger(__name__)


class TestLanguageCode:
    """Test language code enum functionality"""

    def test_language_codes_exist(self):
        """Test that basic language codes exist"""
        assert LanaguageCode.de == "de"
        assert LanaguageCode.en == "en"
        assert LanaguageCode.fr == "fr"

    def test_language_attributes(self):
        """Test that language attributes are properly set"""
        assert hasattr(LanaguageCode.de, "language_name")
        assert LanaguageCode.de.language_name == "German"
        assert LanaguageCode.de.language_name_de == "Deutsch"


class TestConfigModels:
    """Test Pydantic model validation"""

    def test_api_config_valid(self):
        """Test valid API config"""
        config = ApiConfig(base_url="https://api.example.com")
        assert config.base_url == "https://api.example.com"

    def test_scenario_model_valid(self):
        """Test valid scenario model"""
        scenario = Scenario(
            name="Test Scenario",
            situation="Test situation",
            max_turns=10,
            scenario_languages=[LanaguageCode.de, LanaguageCode.en],
        )
        assert scenario.name == "Test Scenario"
        assert scenario.max_turns == 10
        assert len(scenario.scenario_languages) == 2

    def test_scenario_model_defaults(self):
        """Test scenario model with defaults"""
        scenario = Scenario(name="Test", situation="Test situation")
        assert scenario.max_turns is None
        assert scenario.scenario_languages == [LanaguageCode.de]
        assert scenario.skip is False

    def test_config_model_valid(self):
        """Test valid config model"""
        config_data = {
            "api": {"base_url": "https://api.example.com"},
            "corpus_key": "test_corpus",
            "model": "GPT_4_1",
            "prompt_template": "Test template",
            "debug_url_template": (
                "https://debug.example.com/{corpus_key}/"
                "{case_manager_id}/{managed_case_id}"
            ),
            "conversation_url_template": (
                "https://chat.example.com/{corpus_key}/"
                "{case_manager_id}/{managed_case_id}"
            ),
            "scenarios": [
                {
                    "name": "Test Scenario",
                    "situation": "Test situation",
                }
            ],
        }
        config = Config(**config_data)
        assert config.corpus_key == "test_corpus"
        assert config.model == "GPT_4_1"
        assert (
            config.debug_url_template
            == "https://debug.example.com/{corpus_key}/{case_manager_id}/{managed_case_id}"
        )
        assert (
            config.conversation_url_template
            == "https://chat.example.com/{corpus_key}/{case_manager_id}/{managed_case_id}"
        )
        assert len(config.scenarios) == 1

    def test_config_model_defaults(self):
        """Test config model with default values"""
        config_data = {
            "api": {"base_url": "https://api.example.com"},
            "corpus_key": "test_corpus",
            "prompt_template": "Test template",
            "scenarios": [],
        }
        config = Config(**config_data)
        assert config.model == "GPT_4_1"  # Default value
        assert config.max_turns == 20  # Default value
        assert config.test_set_title is None  # Default value
        assert config.debug_url_template is None  # Default value
        assert config.conversation_url_template is None  # Default value

    def test_config_model_invalid(self):
        """Test invalid config model"""
        with pytest.raises(ValidationError):
            Config(api={"base_url": "invalid"})  # Missing required fields

    def test_test_result_record_model(self):
        """Test test result record model"""
        record = BotTestResultRecord(
            test_name="Test",
            test_result=BotTestResult(
                test_passed=BotTestResultStatus.OK, description="Test passed"
            ),
            test_time="2023-01-01T00:00:00Z",
            test_case_id="test_id",
            test_case_description="Test description",
            case_manager_id="cm_id",
            managed_case_id="mc_id",
            corpus_key="test_corpus",
            test_case_language=LanaguageCode.de,
        )
        assert record.test_name == "Test"
        assert record.test_result.test_passed == BotTestResultStatus.OK


class TestConfigLoading:
    """Test configuration loading functionality"""

    def test_load_config_valid_yaml(self):
        """Test loading valid YAML config"""
        yaml_content = """
api:
  base_url: "https://api.example.com"
corpus_key: "test_corpus"
model: "GPT_4_1"
prompt_template: "Test template"
test_set_title: "Test Suite"
debug_url_template: "https://debug.example.com/{corpus_key}/{case_manager_id}/{managed_case_id}"
conversation_url_template:
  "https://chat.example.com/{corpus_key}/{case_manager_id}/{managed_case_id}"
scenarios:
  - name: "Scenario 1"
    situation: "Test situation 1"
    max_turns: 15
  - name: "Scenario 2"
    situation: "Test situation 2"
    skip: true
"""
        with patch("builtins.open", mock_open(read_data=yaml_content)):
            config = load_config("test.yaml")
            assert config.corpus_key == "test_corpus"
            assert config.model == "GPT_4_1"
            assert config.test_set_title == "Test Suite"
            assert (
                config.debug_url_template
                == "https://debug.example.com/{corpus_key}/{case_manager_id}/{managed_case_id}"
            )
            assert (
                config.conversation_url_template
                == "https://chat.example.com/{corpus_key}/{case_manager_id}/{managed_case_id}"
            )
            assert len(config.scenarios) == 2
            assert config.scenarios[0].max_turns == 15
            assert config.scenarios[1].skip is True

    def test_load_config_invalid_yaml(self):
        """Test loading invalid YAML"""
        invalid_yaml = "invalid: yaml: content: ["
        with patch("builtins.open", mock_open(read_data=invalid_yaml)):
            with pytest.raises(Exception):  # Should raise YAML parsing error
                load_config("test.yaml")

    def test_load_config_missing_required_fields(self):
        """Test loading config with missing required fields"""
        incomplete_yaml = """
api:
  base_url: "https://api.example.com"
# Missing corpus_key and prompt_template but model is included
model: "GPT_4_1"
scenarios: []
"""
        with patch("builtins.open", mock_open(read_data=incomplete_yaml)):
            with pytest.raises(ValidationError):
                load_config("test.yaml")


class TestUrlUtilities:
    """Test URL utility functions"""

    def test_make_url_base(self):
        """Test URL base creation"""
        api_cfg = ApiConfig(base_url="https://api.example.com/")
        corpus_key = "test_corpus"
        result = make_url_base(api_cfg, corpus_key)
        assert result == "https://api.example.com/test_corpus"

    def test_make_url_base_no_trailing_slash(self):
        """Test URL base creation without trailing slash"""
        api_cfg = ApiConfig(base_url="https://api.example.com")
        corpus_key = "test_corpus"
        result = make_url_base(api_cfg, corpus_key)
        assert result == "https://api.example.com/test_corpus"

    def test_calc_view_urls_with_templates(self):
        """Test view URL calculation with templates"""
        test_result = BotTestResultRecord(
            test_name="Test",
            test_result=BotTestResult(
                test_passed=BotTestResultStatus.OK, description="Test"
            ),
            test_time="2023-01-01T00:00:00Z",
            test_case_id="test_id",
            test_case_description="Test",
            case_manager_id="cm_123",
            managed_case_id="mc_456",
            corpus_key="test_corpus",
            test_case_language=LanaguageCode.de,
        )

        debug_template = (
            "https://debug.example.com/{corpus_key}/{case_manager_id}/{managed_case_id}"
        )
        conversation_template = (
            "https://chat.example.com/{corpus_key}/{case_manager_id}/{managed_case_id}"
        )

        debug_url, conversation_url = calc_view_urls(
            test_result, debug_template, conversation_template
        )

        assert debug_url == "https://debug.example.com/test_corpus/cm_123/mc_456"
        assert conversation_url == "https://chat.example.com/test_corpus/cm_123/mc_456"

    def test_calc_view_urls_missing_ids(self):
        """Test view URL calculation with missing IDs"""
        test_result = BotTestResultRecord(
            test_name="Test",
            test_result=BotTestResult(
                test_passed=BotTestResultStatus.OK, description="Test"
            ),
            test_time="2023-01-01T00:00:00Z",
            test_case_id="test_id",
            test_case_description="Test",
            case_manager_id="",  # Missing
            managed_case_id="mc_456",
            corpus_key="test_corpus",
            test_case_language=LanaguageCode.de,
        )

        debug_template = (
            "https://debug.example.com/{corpus_key}/{case_manager_id}/{managed_case_id}"
        )

        debug_url, conversation_url = calc_view_urls(test_result, debug_template)

        assert debug_url is None
        assert conversation_url is None


class TestConversationUtilities:
    """Test conversation utility functions"""

    def test_format_conversation(self):
        """Test conversation formatting"""
        conv = {
            "conversations_list": [
                {
                    "conversation_items": [
                        {
                            "display_role": "USER",
                            "content": "Hello",
                            "is_user_visible": True,
                        },
                        {
                            "display_role": "ASSISTANT",
                            "content": "Hi there!",
                            "is_user_visible": True,
                        },
                        {
                            "display_role": "USER",
                            "content": "How are you?",
                            "is_user_visible": True,
                        },
                    ]
                }
            ]
        }

        result = format_conversation(conv)
        expected = (
            "----------\nUser:\nHello\n\n"
            "----------\nAssistant:\nHi there!\n\n"
            "----------\nUser:\nHow are you?\n"
        )
        assert result == expected

    def test_format_conversation_empty(self):
        """Test formatting empty conversation"""
        conv = {"conversations_list": []}
        result = format_conversation(conv)
        assert result == ""

    def test_last_assistant_message(self):
        """Test getting last assistant message"""
        conv = {
            "conversations_list": [
                {
                    "conversation_items": [
                        {"display_role": "USER", "content": "Hello"},
                        {"display_role": "ASSISTANT", "content": "Hi there!"},
                        {"display_role": "USER", "content": "How are you?"},
                        {"display_role": "ASSISTANT", "content": "I'm doing well!"},
                    ]
                }
            ]
        }

        result = last_assistant_message(conv)
        assert result == "I'm doing well!"

    def test_last_assistant_message_none(self):
        """Test getting last assistant message when none exists"""
        conv = {
            "conversations_list": [
                {
                    "conversation_items": [
                        {"display_role": "USER", "content": "Hello"},
                        {"display_role": "USER", "content": "How are you?"},
                    ]
                }
            ]
        }

        result = last_assistant_message(conv)
        assert result is None

    def test_is_completed(self):
        """Test case completion check"""
        conv_completed = {"case_state": "CASE_COMPLETED"}
        conv_waiting = {"case_state": "WAITING_FOR_USER_INPUT"}
        conv_processing = {"case_state": "PROCESSING"}

        assert is_completed(conv_completed) is True
        assert is_completed(conv_waiting) is False
        assert is_completed(conv_processing) is False


@pytest.fixture
def user_message_endpoint(monkeypatch):
    case = {"case_manager_id": "cm_123", "managed_case_id": "mc_456"}
    conversation = {
        "case_state": "WAITING_FOR_USER_INPUT",
        "current_conversation_id": "conv_123",
    }
    post, sleep = Mock(), Mock()
    monkeypatch.setattr(
        "bot_tester.get_case_conversation", Mock(return_value=conversation)
    )
    monkeypatch.setattr("bot_tester.requests.post", post)
    monkeypatch.setattr("bot_tester.time.sleep", sleep)

    def send():
        return send_user_message(
            "https://example.com", case, {}, "test_corpus", "Hello"
        )

    return post, sleep, send


def _http_response(status, body):
    response = requests.Response()
    response.status_code = status
    response._content = body
    return response


@pytest.mark.parametrize(
    "busy_body",
    [
        b'{"retryable":true}',
        b'{"detail":"Case processing is temporarily unavailable."}',
    ],
)
def test_user_message_retries_same_transaction_after_timeout_and_503(
    user_message_endpoint, busy_body
):
    post, sleep, send = user_message_endpoint
    post.side_effect = [
        _http_response(504, b""),
        _http_response(503, busy_body),
        _http_response(201, b'{"conversation_id":"conv_123"}'),
    ]
    assert send() == {"conversation_id": "conv_123"}
    assert post.call_count == 3
    assert post.call_args_list == [post.call_args_list[0]] * 3
    assert post.call_args.kwargs["json"]["transaction_id"]
    assert sleep.call_count == 2


@pytest.mark.parametrize(
    "body",
    [
        b'{"retryable":false,"detail":"Case processing is temporarily unavailable."}',
        b'{"retryable":"true"}',
        b'{"detail":"Service temporarily unavailable"}',
        b"null",
        b"Service Unavailable",
    ],
)
def test_user_message_propagates_other_503s(user_message_endpoint, body):
    post, sleep, send = user_message_endpoint
    post.return_value = _http_response(503, body)
    with pytest.raises(requests.HTTPError) as error:
        send()
    assert error.value.response is post.return_value
    post.assert_called_once()
    sleep.assert_not_called()


def test_user_message_stops_after_five_retries(user_message_endpoint):
    post, sleep, send = user_message_endpoint
    post.return_value = _http_response(503, b'{"retryable":true}')
    with pytest.raises(requests.HTTPError) as error:
        send()
    assert error.value.response is post.return_value
    assert post.call_count == 6
    assert sleep.call_count == 5


class TestApiInteractions:
    """Test API interaction functions (mocked)"""

    @patch("bot_tester.requests.get")
    def test_create_new_case_success(self, mock_get):
        """Test successful case creation"""
        # Mock corpus metadata response
        mock_get.return_value.json.return_value = {
            "ui_settings": {
                "case_manager": {"case_manager_default_case_manager_id": "cm_123"}
            }
        }
        mock_get.return_value.raise_for_status.return_value = None

        # Mock case creation response
        with patch("bot_tester.requests.post") as mock_post:
            mock_post.return_value.json.return_value = {
                "managed_case_id": "mc_456",
                "case_manager_id": "cm_123",
            }
            mock_post.return_value.raise_for_status.return_value = None

            result = create_new_case("https://api.example.com/test_corpus", {}, "test")

            assert result["managed_case_id"] == "mc_456"
            assert result["case_manager_id"] == "cm_123"

    @patch("bot_tester.requests.get")
    def test_get_case_conversation_success(self, mock_get):
        """Test successful conversation retrieval"""
        expected_conversation = {
            "case_state": "WAITING_FOR_USER_INPUT",
            "current_conversation_id": "conv_123",
            "conversations_list": [],
        }
        mock_get.return_value.json.return_value = expected_conversation
        mock_get.return_value.raise_for_status.return_value = None

        case = {"case_manager_id": "cm_123", "managed_case_id": "mc_456"}
        result = get_case_conversation("https://api.example.com/test_corpus", case)

        assert result == expected_conversation

    @patch("bot_tester.requests.post")
    def test_send_user_message_success(self, mock_post):
        """Test successful user message sending"""
        with patch("bot_tester.get_case_conversation") as mock_get_conv:
            mock_get_conv.return_value = {
                "case_state": "WAITING_FOR_USER_INPUT",
                "current_conversation_id": "conv_123",
            }

            mock_post.return_value.json.return_value = {"status": "success"}
            mock_post.return_value.raise_for_status.return_value = None
            mock_post.return_value.status_code = 200

            case = {"case_manager_id": "cm_123", "managed_case_id": "mc_456"}
            result = send_user_message(
                "https://api.example.com/test_corpus",
                case,
                {},
                "test_corpus",
                "Hello",
            )

            assert result == {"status": "success"}

    @patch("bot_tester.requests.post")
    def test_send_user_message_rate_limit_retry(self, mock_post):
        """Test user message sending with rate limit retry"""
        with patch("bot_tester.get_case_conversation") as mock_get_conv:
            mock_get_conv.return_value = {
                "case_state": "WAITING_FOR_USER_INPUT",
                "current_conversation_id": "conv_123",
            }

            # First call returns 429 (rate limit)
            # Second call succeeds
            mock_response_429 = Mock()
            mock_response_429.status_code = 429
            mock_response_success = Mock()
            mock_response_success.status_code = 200
            mock_response_success.json.return_value = {"status": "success"}
            mock_response_success.raise_for_status.return_value = None

            mock_post.side_effect = [mock_response_429, mock_response_success]

            with patch("bot_tester.time.sleep"):  # Mock sleep to speed up test
                case = {"case_manager_id": "cm_123", "managed_case_id": "mc_456"}
                result = send_user_message(
                    "https://api.example.com/test_corpus",
                    case,
                    {},
                    "test_corpus",
                    "Hello",
                )

                assert result == {"status": "success"}
                assert mock_post.call_count == 2

    @patch("bot_tester.get_case_conversation")
    @patch("bot_tester.time.sleep")
    def test_poll_until_user_turn_success(self, mock_sleep, mock_get_conv):
        """Test successful polling until user turn"""
        # First call: bot is still processing
        # Second call: waiting for user input
        mock_get_conv.side_effect = [
            {"case_state": "PROCESSING"},
            {"case_state": "WAITING_FOR_USER_INPUT"},
        ]

        case = {"case_manager_id": "cm_123", "managed_case_id": "mc_456"}
        result = poll_until_user_turn(
            "https://api.example.com/test_corpus", case, {}, test_name="test"
        )

        assert result["case_state"] == "WAITING_FOR_USER_INPUT"
        assert mock_get_conv.call_count == 2

    @patch("bot_tester.get_case_conversation")
    @patch("bot_tester.time.sleep")
    def test_poll_until_user_turn_timeout(self, mock_sleep, mock_get_conv):
        """Test polling timeout"""
        mock_get_conv.return_value = {"case_state": "PROCESSING"}

        case = {"case_manager_id": "cm_123", "managed_case_id": "mc_456"}

        with pytest.raises(RuntimeError, match="Timeout waiting for bot response"):
            poll_until_user_turn(
                "https://api.example.com/test_corpus",
                case,
                {},
                max_retries=2,
                test_name="test",
            )


class TestReportGeneration:
    """Test report generation functionality"""

    def test_calc_report_html_basic(self):
        """Test basic HTML report generation"""
        test_results_report = BotTestResultsReport(
            test_results=[
                BotTestResultRecord(
                    test_name="Test 1",
                    test_result=BotTestResult(
                        test_passed=BotTestResultStatus.OK, description="Passed"
                    ),
                    test_time="2023-01-01T00:00:00Z",
                    test_case_id="test_id",
                    test_case_description="Test description",
                    case_manager_id="cm_123",
                    managed_case_id="mc_456",
                    corpus_key="test_corpus",
                    test_case_language=LanaguageCode.de,
                )
            ],
            test_set_title="Test Suite",
            test_run_start_time="2023-01-01T00:00:00+00:00",
        )

        html = calc_report_html(test_results_report)

        assert "Chatbot Test Report (Test Suite)" in html
        assert "Test 1" in html
        assert "text-success" in html  # Success styling for OK status
        assert "Passed" in html

    def test_calc_report_html_mixed_results(self):
        """Test HTML report with mixed test results"""
        test_results_report = BotTestResultsReport(
            test_results=[
                BotTestResultRecord(
                    test_name="Test OK",
                    test_result=BotTestResult(
                        test_passed=BotTestResultStatus.OK, description="Passed"
                    ),
                    test_time="2023-01-01T00:00:00Z",
                    test_case_id="test_id",
                    test_case_description="Test description",
                    case_manager_id="cm_123",
                    managed_case_id="mc_456",
                    corpus_key="test_corpus",
                    test_case_language=LanaguageCode.de,
                ),
                BotTestResultRecord(
                    test_name="Test NOK",
                    test_result=BotTestResult(
                        test_passed=BotTestResultStatus.NOK, description="Failed"
                    ),
                    test_time="2023-01-01T00:00:00Z",
                    test_case_id="test_id",
                    test_case_description="Test description",
                    case_manager_id="cm_123",
                    managed_case_id="mc_456",
                    corpus_key="test_corpus",
                    test_case_language=LanaguageCode.en,
                ),
                BotTestResultRecord(
                    test_name="Test Skipped",
                    test_result=BotTestResult(
                        test_passed=BotTestResultStatus.SKIPPED, description="Skipped"
                    ),
                    test_time="2023-01-01T00:00:00Z",
                    test_case_id="test_id",
                    test_case_description="Test description",
                    case_manager_id="cm_123",
                    managed_case_id="mc_456",
                    corpus_key="test_corpus",
                    test_case_language=LanaguageCode.fr,
                ),
            ],
            test_set_title="Mixed Results",
            test_run_start_time="2023-01-01T00:00:00+00:00",
        )

        html = calc_report_html(test_results_report)

        assert "Test OK" in html
        assert "Test NOK" in html
        assert "Test Skipped" in html
        assert "text-success" in html  # OK styling
        assert "text-danger" in html  # NOK styling
        assert "text-secondary" in html  # SKIPPED styling

    @patch("bot_tester.boto3.client")
    def test_publish_report_to_s3_success(self, mock_boto_client):
        """Test successful S3 report publishing"""
        mock_s3_client = Mock()
        mock_boto_client.return_value = mock_s3_client

        test_results_report = BotTestResultsReport(
            test_results=[],
            test_set_title="Test",
            test_run_start_time="2023-01-01T00:00:00+00:00",
        )

        with patch("bot_tester.os.environ.get") as mock_env:
            mock_env.return_value = "eu-central-2"

            result_url = publish_report_to_s3(
                "s3://test-bucket/reports/test.html", test_results_report
            )

            # Verify S3 client was called correctly
            mock_s3_client.put_object.assert_called_once()
            call_args = mock_s3_client.put_object.call_args
            assert call_args[1]["Bucket"] == "test-bucket"
            assert call_args[1]["Key"] == "reports/test.html"
            assert call_args[1]["ContentType"] == "text/html"

            # Verify return URL
            assert (
                result_url
                == "https://test-bucket.s3.eu-central-2.amazonaws.com/reports/test.html"
            )

    def test_publish_report_to_s3_invalid_url(self):
        """Test S3 publishing with invalid URL"""
        test_results_report = BotTestResultsReport(
            test_results=[],
            test_set_title="Test",
            test_run_start_time="2023-01-01T00:00:00+00:00",
        )

        with pytest.raises(ValueError, match="Invalid S3 URL"):
            publish_report_to_s3("https://not-s3.com/test", test_results_report)


class TestEdgeCases:
    """Test edge cases and error conditions"""

    def test_empty_scenarios_list(self):
        """Test handling empty scenarios list"""
        config_data = {
            "api": {"base_url": "https://api.example.com"},
            "corpus_key": "test_corpus",
            "prompt_template": "Test template",
            "scenarios": [],  # Empty list
        }
        config = Config(**config_data)
        assert len(config.scenarios) == 0

    def test_scenario_with_unsupported_language(self):
        """Test scenario with invalid language code (should raise ValidationError)"""
        # This should raise a ValidationError since LanaguageCode is a strict enum
        with pytest.raises(ValidationError):
            Scenario(
                name="Test",
                situation="Test situation",
                scenario_languages=["xx"],  # Non-existent language code
            )

    def test_conversation_with_missing_fields(self):
        """Test conversation handling with missing fields"""
        conv = {"conversations_list": [{"conversation_items": []}]}
        result = format_conversation(conv)
        assert result == ""

    def test_conversation_with_malformed_items(self):
        """Test conversation with malformed items"""
        conv = {
            "conversations_list": [
                {
                    "conversation_items": [
                        {
                            "display_role": "USER",
                            "is_user_visible": True,
                        },  # Missing content
                        {
                            "content": "Hello",
                            "is_user_visible": True,
                        },  # Missing display_role
                        {
                            "display_role": "ASSISTANT",
                            "content": "Hi",
                            "is_user_visible": True,
                        },  # Valid
                    ]
                }
            ]
        }

        # The function should handle missing fields gracefully
        result = format_conversation(conv)
        # Should only include the valid item
        assert "Assistant:\nHi" in result


class TestScenarioExecution:
    """Test scenario execution functionality"""

    @patch("bot_tester.create_new_case")
    @patch("bot_tester.poll_until_user_turn")
    @patch("bot_tester.send_user_message")
    @patch("bot_tester.is_completed")
    @patch("bot_tester.last_assistant_message")
    def test_run_scenario_basic_completion(
        self,
        mock_last_msg,
        mock_is_completed,
        mock_send_message,
        mock_poll,
        mock_create_case,
    ):
        """Test basic scenario completion without AI evaluation"""
        # Setup mocks
        mock_create_case.return_value = {
            "case_manager_id": "cm123",
            "managed_case_id": "mc456",
        }
        mock_poll.return_value = {
            "case_state": "WAITING_FOR_USER_INPUT",
            "conversations_list": [],
        }
        mock_send_message.return_value = {}
        mock_is_completed.side_effect = [
            False,  # First call in the loop - not completed
            True,  # Second call in the loop - completed, breaks loop
            True,  # Third call after loop - still completed
        ]
        mock_last_msg.return_value = "Bot response"

        # Create test scenario
        scenario = Scenario(
            name="Test Scenario",
            situation="Test situation",
            scenario_languages=[LanaguageCode.en],
        )

        # Create test config
        api_config = ApiConfig(base_url="https://test.example.com")
        config = Config(
            api=api_config,
            corpus_key="test_corpus",
            prompt_template="Test: {situation}",
        )

        # Mock Ask object
        ask_mock = MagicMock()

        # Run scenario
        results = run_scenario(scenario, config, ask_mock)

        # Verify results
        assert len(results) == 1
        result = results[0]
        assert result.test_name == "Test Scenario"
        assert result.test_result.test_passed == BotTestResultStatus.OK
        assert "Case completed successfully" in result.test_result.description
        assert result.case_manager_id == "cm123"
        assert result.managed_case_id == "mc456"
        assert result.corpus_key == "test_corpus"
        assert result.test_case_language == LanaguageCode.en

    @patch("bot_tester.create_new_case")
    @patch("bot_tester.poll_until_user_turn")
    @patch("bot_tester.send_user_message")
    @patch("bot_tester.is_completed")
    @patch("bot_tester.last_assistant_message")
    @patch("bot_tester.format_conversation")
    @patch("bot_tester.get_case_conversation")
    def test_run_scenario_with_ai_evaluation_success(
        self,
        mock_get_conversation,
        mock_format_conv,
        mock_last_msg,
        mock_is_completed,
        mock_send_message,
        mock_poll,
        mock_create_case,
    ):
        """Test scenario with AI evaluation that succeeds"""
        # Setup mocks
        mock_create_case.return_value = {
            "case_manager_id": "cm123",
            "managed_case_id": "mc456",
        }
        mock_poll.return_value = {"case_state": "WAITING_FOR_USER_INPUT"}
        mock_send_message.return_value = {}
        mock_is_completed.side_effect = [
            False,  # First call in the loop - not completed
            True,  # Second call in the loop - completed, breaks loop
            True,  # Third call after loop - still completed
        ]
        mock_last_msg.return_value = "Bot response"
        mock_format_conv.return_value = "USER: Test\nASSISTANT: Bot response"
        mock_get_conversation.return_value = {"conversations_list": []}

        # Create scenario with check template
        scenario = Scenario(
            name="AI Test Scenario",
            situation="Test AI evaluation",
            check_instructions="Check: {situation}\n{conversation}",
            scenario_languages=[LanaguageCode.de],
        )

        api_config = ApiConfig(base_url="https://test.example.com")
        config = Config(
            api=api_config,
            corpus_key="test_corpus",
            judge_model="GPT_6_2_ASTRA",
            judge_reasoning_effort="medium",
            prompt_template="Test: {situation}",
        )

        # Mock Ask object to return success
        ask_mock = MagicMock()
        ask_mock.ask.return_value = (
            '{"test_passed": "OK", "description": "SUCCESS: Test passed after 1 turns"}'
        )

        results = run_scenario(scenario, config, ask_mock)

        user_call, judge_call = ask_mock.ask.call_args_list
        assert user_call.kwargs == {}
        assert judge_call.kwargs["model"].value == "gpt-6.2-astra"
        assert judge_call.kwargs["reasoning_effort"] == "medium"
        assert judge_call.kwargs["max_tokens"] == 8192
        assert len(results) == 1
        result = results[0]
        assert result.test_result.test_passed == BotTestResultStatus.OK
        assert "Test passed after 1 turns" in result.test_result.description
        assert "SUCCESS: Test passed" in result.test_result.description

    @patch("bot_tester.create_new_case")
    @patch("bot_tester.poll_until_user_turn")
    @patch("bot_tester.send_user_message")
    @patch("bot_tester.is_completed")
    @patch("bot_tester.last_assistant_message")
    @patch("bot_tester.format_conversation")
    def test_run_scenario_max_turns_reached(
        self,
        mock_format_conv,
        mock_last_msg,
        mock_is_completed,
        mock_send_message,
        mock_poll,
        mock_create_case,
    ):
        """Test scenario that reaches maximum turns"""
        # Setup mocks
        mock_create_case.return_value = {
            "case_manager_id": "cm123",
            "managed_case_id": "mc456",
        }
        mock_poll.return_value = {"case_state": "WAITING_FOR_USER_INPUT"}
        mock_send_message.return_value = {}
        mock_is_completed.return_value = False  # Never completes
        mock_last_msg.return_value = "Bot response"
        mock_format_conv.return_value = "USER: Test\nASSISTANT: Bot response"

        scenario = Scenario(
            name="Max Turns Test",
            situation="Test max turns",
            max_turns=2,  # Low limit for testing
            scenario_languages=[LanaguageCode.fr],
        )

        api_config = ApiConfig(base_url="https://test.example.com")
        config = Config(
            api=api_config,
            corpus_key="test_corpus",
            prompt_template="Test: {situation}",
        )

        ask_mock = MagicMock()
        ask_mock.ask.return_value = "Test user response"
        results = run_scenario(scenario, config, ask_mock)

        assert len(results) == 1
        result = results[0]
        assert result.test_result.test_passed == BotTestResultStatus.NOK
        assert "Konversation nicht abgeschlossen." in result.test_result.description

    def test_run_scenario_skipped(self):
        """Test skipped scenario"""
        scenario = Scenario(
            name="Skipped Test",
            situation="This should be skipped",
            skip=True,
            scenario_languages=[LanaguageCode.es],
        )

        api_config = ApiConfig(base_url="https://test.example.com")
        config = Config(
            api=api_config,
            corpus_key="test_corpus",
            prompt_template="Test: {situation}",
        )

        ask_mock = MagicMock()
        results = run_scenario(scenario, config, ask_mock)

        assert len(results) == 1
        result = results[0]
        assert result.test_result.test_passed == BotTestResultStatus.SKIPPED
        assert "Test skipped as configured" in result.test_result.description

    @patch("bot_tester.create_new_case")
    def test_run_scenario_with_exception(self, mock_create_case):
        """Test scenario that raises an exception"""
        mock_create_case.side_effect = requests.exceptions.RequestException("API Error")

        scenario = Scenario(
            name="Error Test",
            situation="This will fail",
            scenario_languages=[LanaguageCode.it],
        )

        api_config = ApiConfig(base_url="https://test.example.com")
        config = Config(
            api=api_config,
            corpus_key="test_corpus",
            prompt_template="Test: {situation}",
        )

        ask_mock = MagicMock()
        results = run_scenario(scenario, config, ask_mock)

        assert len(results) == 1
        result = results[0]
        assert result.test_result.test_passed == BotTestResultStatus.NOK
        assert (
            "Fehler beim Verarbeiten des Szenarios: API Error"
            in result.test_result.description
        )

    def test_run_scenario_multiple_languages(self):
        """Test scenario with multiple languages"""
        scenario = Scenario(
            name="Multi-Language Test",
            situation="Multi-language test",
            scenario_languages=[LanaguageCode.de, LanaguageCode.en, LanaguageCode.fr],
            skip=True,  # Skip to avoid API calls
        )

        api_config = ApiConfig(base_url="https://test.example.com")
        config = Config(
            api=api_config,
            corpus_key="test_corpus",
            prompt_template="Test: {situation}",
        )

        ask_mock = MagicMock()
        results = run_scenario(scenario, config, ask_mock)

        # Should return one result per language
        assert len(results) == 3
        languages = [result.test_case_language for result in results]
        assert LanaguageCode.de in languages
        assert LanaguageCode.en in languages
        assert LanaguageCode.fr in languages

        # All should be skipped
        for result in results:
            assert result.test_result.test_passed == BotTestResultStatus.SKIPPED

    @patch("bot_tester.create_new_case")
    @patch("bot_tester.poll_until_user_turn")
    @patch("bot_tester.send_user_message")
    @patch("bot_tester.is_completed")
    @patch("bot_tester.last_assistant_message")
    @patch("bot_tester.format_conversation")
    def test_run_scenario_respects_global_max_turns(
        self,
        mock_format_conv,
        mock_last_msg,
        mock_is_completed,
        mock_send_message,
        mock_poll,
        mock_create_case,
    ):
        """Test that scenario respects global max_turns when not specified at scenario level"""
        # Setup mocks
        mock_create_case.return_value = {
            "case_manager_id": "cm123",
            "managed_case_id": "mc456",
        }
        mock_poll.return_value = {
            "case_state": "WAITING_FOR_USER_INPUT",
            "conversations_list": [],
        }
        mock_send_message.return_value = {}
        mock_is_completed.return_value = False  # Never completes
        mock_last_msg.return_value = "Bot response"
        mock_format_conv.return_value = "Conversation text"

        # Create scenario WITHOUT specifying max_turns (should use global config)
        scenario = Scenario(
            name="Global Max Turns Test",
            situation="Test global max turns",
            scenario_languages=[LanaguageCode.de],
        )

        # Verify that max_turns is None (not 20)
        assert scenario.max_turns is None

        api_config = ApiConfig(base_url="https://test.example.com")
        config = Config(
            api=api_config,
            corpus_key="test_corpus",
            prompt_template="Test: {situation}",
            max_turns=5,  # Global config sets max_turns to 5
        )

        ask_mock = MagicMock()
        ask_mock.ask.return_value = MagicMock(
            choices=[MagicMock(message=MagicMock(content="Test response"))]
        )

        results = run_scenario(scenario, config, ask_mock)

        # Should have tried exactly 5 turns (global max_turns)
        assert mock_send_message.call_count == 5
        assert len(results) == 1
        assert results[0].test_result.test_passed == BotTestResultStatus.NOK
        assert "nicht abgeschlossen" in results[0].test_result.description

    @patch("bot_tester.create_new_case")
    @patch("bot_tester.poll_until_user_turn")
    @patch("bot_tester.send_user_message")
    @patch("bot_tester.is_completed")
    @patch("bot_tester.last_assistant_message")
    @patch("bot_tester.format_conversation")
    def test_run_scenario_respects_scenario_max_turns_over_global(
        self,
        mock_format_conv,
        mock_last_msg,
        mock_is_completed,
        mock_send_message,
        mock_poll,
        mock_create_case,
    ):
        """Test that scenario-level max_turns overrides global config"""
        # Setup mocks
        mock_create_case.return_value = {
            "case_manager_id": "cm123",
            "managed_case_id": "mc456",
        }
        mock_poll.return_value = {
            "case_state": "WAITING_FOR_USER_INPUT",
            "conversations_list": [],
        }
        mock_send_message.return_value = {}
        mock_is_completed.return_value = False  # Never completes
        mock_last_msg.return_value = "Bot response"
        mock_format_conv.return_value = "Conversation text"

        # Create scenario WITH explicit max_turns
        scenario = Scenario(
            name="Scenario Max Turns Test",
            situation="Test scenario max turns",
            max_turns=3,  # Explicitly set to 3
            scenario_languages=[LanaguageCode.de],
        )

        api_config = ApiConfig(base_url="https://test.example.com")
        config = Config(
            api=api_config,
            corpus_key="test_corpus",
            prompt_template="Test: {situation}",
            max_turns=10,  # Global config has different value
        )

        ask_mock = MagicMock()
        ask_mock.ask.return_value = MagicMock(
            choices=[MagicMock(message=MagicMock(content="Test response"))]
        )

        results = run_scenario(scenario, config, ask_mock)

        # Should have tried exactly 3 turns (scenario max_turns)
        assert mock_send_message.call_count == 3
        assert len(results) == 1
        assert results[0].test_result.test_passed == BotTestResultStatus.NOK

    @patch("bot_tester.create_new_case")
    @patch("bot_tester.poll_until_user_turn")
    @patch("bot_tester.send_user_message")
    @patch("bot_tester.is_completed")
    @patch("bot_tester.last_assistant_message")
    @patch("bot_tester.format_conversation")
    def test_run_scenario_defaults_to_20_when_no_config(
        self,
        mock_format_conv,
        mock_last_msg,
        mock_is_completed,
        mock_send_message,
        mock_poll,
        mock_create_case,
    ):
        """Test that max_turns defaults to 20 when neither scenario nor config specify it"""
        # Setup mocks
        mock_create_case.return_value = {
            "case_manager_id": "cm123",
            "managed_case_id": "mc456",
        }
        mock_poll.return_value = {
            "case_state": "WAITING_FOR_USER_INPUT",
            "conversations_list": [],
        }
        mock_send_message.return_value = {}
        mock_is_completed.return_value = False  # Never completes
        mock_last_msg.return_value = "Bot response"
        mock_format_conv.return_value = "Conversation text"

        # Create scenario WITHOUT max_turns
        scenario = Scenario(
            name="Default Max Turns Test",
            situation="Test default max turns",
            scenario_languages=[LanaguageCode.de],
        )

        api_config = ApiConfig(base_url="https://test.example.com")
        # Create config without explicit max_turns (uses default of 20)
        config = Config(
            api=api_config,
            corpus_key="test_corpus",
            prompt_template="Test: {situation}",
        )

        ask_mock = MagicMock()
        ask_mock.ask.return_value = MagicMock(
            choices=[MagicMock(message=MagicMock(content="Test response"))]
        )

        results = run_scenario(scenario, config, ask_mock)

        # Should have tried exactly 20 turns (default)
        assert mock_send_message.call_count == 20
        assert len(results) == 1
        assert results[0].test_result.test_passed == BotTestResultStatus.NOK

    @patch("bot_tester.create_new_case")
    @patch("bot_tester.poll_until_user_turn")
    @patch("bot_tester.send_user_message")
    @patch("bot_tester.is_completed")
    @patch("bot_tester.last_assistant_message")
    @patch("bot_tester.format_conversation")
    @patch("bot_tester.get_case_conversation")
    def test_run_scenario_accept_incomplete_case_with_check_instructions(
        self,
        mock_get_conversation,
        mock_format_conv,
        mock_last_msg,
        mock_is_completed,
        mock_send_message,
        mock_poll,
        mock_create_case,
    ):
        """Test that accept_incomplete_case=True allows running check prompts on incomplete cases"""
        # Setup mocks
        mock_create_case.return_value = {
            "case_manager_id": "cm123",
            "managed_case_id": "mc456",
        }
        mock_poll.return_value = {
            "case_state": "WAITING_FOR_USER_INPUT",
            "conversations_list": [],
        }
        mock_send_message.return_value = {}
        mock_is_completed.return_value = False  # Case never completes
        mock_last_msg.return_value = "Bot response"
        mock_format_conv.return_value = "User: Hello\nAssistant: Hi there"
        mock_get_conversation.return_value = {
            "case_state": "WAITING_FOR_USER_INPUT",
            "conversations_list": [],
        }

        # Create scenario with accept_incomplete_case=True and check_instructions
        scenario = Scenario(
            name="Accept Incomplete Test",
            situation="Test incomplete case acceptance",
            max_turns=3,
            accept_incomplete_case=True,
            check_instructions="Check if the conversation made progress",
            scenario_languages=[LanaguageCode.de],
        )

        api_config = ApiConfig(base_url="https://test.example.com")
        config = Config(
            api=api_config,
            corpus_key="test_corpus",
            prompt_template="Test: {situation}",
            check_template="Check: {check_instructions}\nCase status: {case_completion_status}",
        )

        ask_mock = MagicMock()
        # First response for user messages
        ask_mock.ask.return_value = MagicMock(
            choices=[MagicMock(message=MagicMock(content="Test response"))]
        )

        # Mock the check prompt response - LLM decides it's OK despite incomplete
        check_result = json.dumps(
            {
                "test_passed": "OK",
                "description": "Conversation made good progress even though not completed",
            }
        )

        def ask_side_effect(messages, **kwargs):
            # If it's the check prompt (contains "Check:")
            if any("Check:" in str(msg) for msg in messages):
                return MagicMock(
                    choices=[MagicMock(message=MagicMock(content=check_result))]
                )
            # Otherwise it's a user message prompt
            return MagicMock(
                choices=[MagicMock(message=MagicMock(content="Test response"))]
            )

        ask_mock.ask.side_effect = ask_side_effect

        results = run_scenario(scenario, config, ask_mock)

        # Should have tried 3 turns
        assert mock_send_message.call_count == 3
        assert len(results) == 1
        # Should pass because LLM evaluated it as OK
        assert results[0].test_result.test_passed == BotTestResultStatus.OK
        assert "good progress" in results[0].test_result.description

    @patch("bot_tester.create_new_case")
    @patch("bot_tester.poll_until_user_turn")
    @patch("bot_tester.send_user_message")
    @patch("bot_tester.is_completed")
    @patch("bot_tester.last_assistant_message")
    @patch("bot_tester.format_conversation")
    @patch("bot_tester.get_case_conversation")
    def test_run_scenario_accept_incomplete_case_llm_fails_it(
        self,
        mock_get_conversation,
        mock_format_conv,
        mock_last_msg,
        mock_is_completed,
        mock_send_message,
        mock_poll,
        mock_create_case,
    ):
        """Test that LLM can still fail an incomplete case when accept_incomplete_case=True"""
        # Setup mocks
        mock_create_case.return_value = {
            "case_manager_id": "cm123",
            "managed_case_id": "mc456",
        }
        mock_poll.return_value = {
            "case_state": "WAITING_FOR_USER_INPUT",
            "conversations_list": [],
        }
        mock_send_message.return_value = {}
        mock_is_completed.return_value = False  # Case never completes
        mock_last_msg.return_value = "Bot response"
        mock_format_conv.return_value = "User: Hello\nAssistant: Goodbye"
        mock_get_conversation.return_value = {
            "case_state": "WAITING_FOR_USER_INPUT",
            "conversations_list": [],
        }

        # Create scenario with accept_incomplete_case=True
        scenario = Scenario(
            name="Accept Incomplete But LLM Fails",
            situation="Test that LLM can fail incomplete case",
            max_turns=2,
            accept_incomplete_case=True,
            check_instructions="Verify the bot provided helpful information",
            scenario_languages=[LanaguageCode.en],
        )

        api_config = ApiConfig(base_url="https://test.example.com")
        config = Config(
            api=api_config,
            corpus_key="test_corpus",
            prompt_template="Test: {situation}",
        )

        # Mock the check prompt response - LLM decides it's NOK
        check_result = json.dumps(
            {
                "test_passed": "NOK",
                "description": "Bot did not provide helpful information, case incomplete",
            }
        )

        ask_mock = MagicMock()
        call_count = [0]

        def ask_side_effect(messages, **kwargs):
            call_count[0] += 1
            # First 2 calls are user message prompts, 3rd call is the check prompt
            if call_count[0] <= 2:
                return MagicMock(
                    choices=[MagicMock(message=MagicMock(content="Test response"))]
                )
            else:
                return MagicMock(
                    choices=[MagicMock(message=MagicMock(content=check_result))]
                )

        ask_mock.ask.side_effect = ask_side_effect

        results = run_scenario(scenario, config, ask_mock)

        assert len(results) == 1
        # Should fail because LLM evaluated it as NOK
        assert results[0].test_result.test_passed == BotTestResultStatus.NOK
        assert "did not provide helpful" in results[0].test_result.description

    @patch("bot_tester.create_new_case")
    @patch("bot_tester.poll_until_user_turn")
    @patch("bot_tester.send_user_message")
    @patch("bot_tester.is_completed")
    @patch("bot_tester.last_assistant_message")
    @patch("bot_tester.format_conversation")
    def test_run_scenario_accept_incomplete_without_check_instructions(
        self,
        mock_format_conv,
        mock_last_msg,
        mock_is_completed,
        mock_send_message,
        mock_poll,
        mock_create_case,
    ):
        """Test accept_incomplete_case=True without check_instructions marks as OK"""
        # Setup mocks
        mock_create_case.return_value = {
            "case_manager_id": "cm123",
            "managed_case_id": "mc456",
        }
        mock_poll.return_value = {
            "case_state": "WAITING_FOR_USER_INPUT",
            "conversations_list": [],
        }
        mock_send_message.return_value = {}
        mock_is_completed.return_value = False  # Case never completes
        mock_last_msg.return_value = "Bot response"
        mock_format_conv.return_value = "Conversation"

        # Create scenario with accept_incomplete_case=True but no check_instructions
        scenario = Scenario(
            name="Accept Incomplete No Check",
            situation="Test incomplete without checks",
            max_turns=2,
            accept_incomplete_case=True,
            scenario_languages=[LanaguageCode.de],
        )

        api_config = ApiConfig(base_url="https://test.example.com")
        config = Config(
            api=api_config,
            corpus_key="test_corpus",
            prompt_template="Test: {situation}",
        )

        ask_mock = MagicMock()
        ask_mock.ask.return_value = MagicMock(
            choices=[MagicMock(message=MagicMock(content="Test response"))]
        )

        results = run_scenario(scenario, config, ask_mock)

        assert len(results) == 1
        # Should pass because accept_incomplete_case=True and no check instructions
        assert results[0].test_result.test_passed == BotTestResultStatus.OK
        assert "accepted as incomplete" in results[0].test_result.description

    @patch("bot_tester.create_new_case")
    @patch("bot_tester.poll_until_user_turn")
    @patch("bot_tester.send_user_message")
    @patch("bot_tester.is_completed")
    @patch("bot_tester.last_assistant_message")
    @patch("bot_tester.format_conversation")
    def test_run_scenario_reject_incomplete_case_by_default(
        self,
        mock_format_conv,
        mock_last_msg,
        mock_is_completed,
        mock_send_message,
        mock_poll,
        mock_create_case,
    ):
        """Test that incomplete cases fail by default (accept_incomplete_case=False)"""
        # Setup mocks
        mock_create_case.return_value = {
            "case_manager_id": "cm123",
            "managed_case_id": "mc456",
        }
        mock_poll.return_value = {
            "case_state": "WAITING_FOR_USER_INPUT",
            "conversations_list": [],
        }
        mock_send_message.return_value = {}
        mock_is_completed.return_value = False  # Case never completes
        mock_last_msg.return_value = "Bot response"
        mock_format_conv.return_value = "Conversation"

        # Create scenario WITHOUT accept_incomplete_case (defaults to False)
        scenario = Scenario(
            name="Reject Incomplete Default",
            situation="Test default incomplete rejection",
            max_turns=2,
            check_instructions="Some check",  # Has check instructions but won't run
            scenario_languages=[LanaguageCode.de],
        )

        api_config = ApiConfig(base_url="https://test.example.com")
        config = Config(
            api=api_config,
            corpus_key="test_corpus",
            prompt_template="Test: {situation}",
        )

        ask_mock = MagicMock()
        ask_mock.ask.return_value = MagicMock(
            choices=[MagicMock(message=MagicMock(content="Test response"))]
        )

        results = run_scenario(scenario, config, ask_mock)

        assert len(results) == 1
        # Should fail because case not completed and accept_incomplete_case=False
        assert results[0].test_result.test_passed == BotTestResultStatus.NOK
        assert "nicht abgeschlossen" in results[0].test_result.description


class TestMainFunctionIntegration:
    """Test main function integration"""

    @patch("bot_tester.load_config")
    @patch("bot_tester.AskLean")
    @patch("bot_tester.safe_run_scenario")
    @patch("bot_tester.argparse.ArgumentParser.parse_args")
    @patch("bot_tester.os.environ.get")
    def test_main_function_ask_creation(
        self,
        mock_env_get,
        mock_parse_args,
        mock_safe_run,
        mock_ask_class,
        mock_load_config,
        tmp_path,
    ):
        """Test that main function creates AskLean object correctly with model from config"""
        # Mock config with model field
        mock_config = Config(
            api=ApiConfig(base_url="https://test.com"),
            corpus_key="test_corpus",
            model="GPT_4_1",
            prompt_template="Test: {situation}",
            scenarios=[],
        )
        mock_load_config.return_value = mock_config

        # Mock args with temporary directory
        mock_args = Mock()
        mock_args.config = "test.yaml"
        mock_args.corpus_key = "test_corpus"
        mock_args.results_dir = str(tmp_path)  # Use pytest tmp_path fixture
        mock_args.publish_s3_url = None
        mock_args.debug_url_template = None
        mock_args.conversation_url_template = None
        mock_parse_args.return_value = mock_args

        # Mock environment
        mock_env_get.return_value = "test_openai_key"

        # Mock Ask instance
        mock_ask_instance = Mock()
        mock_ask_class.return_value = mock_ask_instance

        # Mock safe_run_scenario to return empty results
        mock_safe_run.return_value = []

        # Import and run main
        from bot_tester import main

        with pytest.raises(SystemExit) as exc_info:
            main()

        # Verify it exits with code 0 (success) when no scenarios to run
        assert exc_info.value.code == 0

        # Verify AskLean was created with correct model
        mock_ask_class.assert_called_once()
        call_args = mock_ask_class.call_args
        assert call_args[1]["openai_api_key"] == "test_openai_key"
        # The model should be accessed as an attribute from AskLean.OPENAI_MODEL
        assert "model" in call_args[1]

        # Verify that test results file would be created in the temporary directory
        expected_results_file = tmp_path / "test_results.json"
        # The file should exist after running main (mocked scenario returns empty results)
        assert expected_results_file.exists()

    @patch("bot_tester.load_config")
    @patch("bot_tester.AskLean")
    @patch("bot_tester.safe_run_scenario")
    @patch("bot_tester.argparse.ArgumentParser.parse_args")
    @patch("bot_tester.os.environ.get")
    def test_main_function_results_file_output(
        self,
        mock_env_get,
        mock_parse_args,
        mock_safe_run,
        mock_ask_class,
        mock_load_config,
        tmp_path,
    ):
        """Test that main function creates results file in specified directory"""
        # Mock config with at least one scenario
        mock_scenario = Scenario(name="Test Scenario", situation="Test situation")
        mock_config = Config(
            api=ApiConfig(base_url="https://test.com"),
            corpus_key="test_corpus",
            prompt_template="Test: {situation}",
            scenarios=[
                mock_scenario
            ],  # Add a scenario so safe_run_scenario gets called
        )
        mock_load_config.return_value = mock_config

        # Mock args with temporary directory
        mock_args = Mock()
        mock_args.config = "test.yaml"
        mock_args.corpus_key = "test_corpus"
        mock_args.results_dir = str(tmp_path)
        mock_args.publish_s3_url = None
        mock_args.debug_url_template = None
        mock_args.conversation_url_template = None
        mock_parse_args.return_value = mock_args

        # Mock environment and AskLean
        mock_env_get.return_value = "test_openai_key"
        mock_ask_instance = Mock()
        mock_ask_class.return_value = mock_ask_instance

        # Mock safe_run_scenario to return a test result
        mock_test_result = BotTestResultRecord(
            test_name="Test Result",
            test_result=BotTestResult(
                test_passed=BotTestResultStatus.OK, description="Test passed"
            ),
            test_time="2023-01-01T00:00:00Z",
            test_case_id="test_id",
            test_case_description="Test description",
            case_manager_id="cm_123",
            managed_case_id="mc_456",
            corpus_key="test_corpus",
            test_case_language=LanaguageCode.de,
        )
        mock_safe_run.return_value = [mock_test_result]

        # Import and run main
        from bot_tester import main

        with pytest.raises(SystemExit) as exc_info:
            main()

        # Verify it exits with code 0 (success) when tests pass
        assert exc_info.value.code == 0

        # Verify that test results file was created in the temporary directory
        results_file = tmp_path / "test_results.json"
        assert results_file.exists()

        # Verify the contents of the results file
        import json

        with open(results_file) as f:
            results_data = json.load(f)

        assert "test_results" in results_data
        assert len(results_data["test_results"]) == 1
        assert results_data["test_results"][0]["test_name"] == "Test Result"

    @patch("bot_tester.load_config")
    @patch("bot_tester.AskLean")
    @patch("bot_tester.safe_run_scenario")
    @patch("bot_tester.argparse.ArgumentParser.parse_args")
    @patch("bot_tester.os.environ.get")
    def test_main_function_exit_code_with_failed_tests(
        self,
        mock_env_get,
        mock_parse_args,
        mock_safe_run,
        mock_ask_class,
        mock_load_config,
        tmp_path,
    ):
        """Test that main function exits with code 1 when tests fail"""
        # Mock config with test scenario
        mock_scenario = Scenario(name="Test Scenario", situation="Test situation")
        mock_config = Config(
            api=ApiConfig(base_url="https://test.com"),
            corpus_key="test_corpus",
            prompt_template="Test: {situation}",
            scenarios=[mock_scenario],
        )
        mock_load_config.return_value = mock_config

        # Mock args
        mock_args = Mock()
        mock_args.config = "test.yaml"
        mock_args.corpus_key = "test_corpus"
        mock_args.results_dir = str(tmp_path)
        mock_args.publish_s3_url = None
        mock_args.debug_url_template = None
        mock_args.conversation_url_template = None
        mock_parse_args.return_value = mock_args

        # Mock environment and Ask
        mock_env_get.return_value = "test_openai_key"
        mock_ask_instance = Mock()
        mock_ask_class.return_value = mock_ask_instance

        # Mock safe_run_scenario to return failed test results
        failed_test_result = BotTestResultRecord(
            test_name="Failed Test",
            test_result=BotTestResult(
                test_passed=BotTestResultStatus.NOK, description="Test failed"
            ),
            test_time="2023-01-01T00:00:00Z",
            test_case_id="test_id",
            test_case_description="Test description",
            case_manager_id="cm_123",
            managed_case_id="mc_456",
            corpus_key="test_corpus",
            test_case_language=LanaguageCode.de,
        )
        passed_test_result = BotTestResultRecord(
            test_name="Passed Test",
            test_result=BotTestResult(
                test_passed=BotTestResultStatus.OK, description="Test passed"
            ),
            test_time="2023-01-01T00:00:00Z",
            test_case_id="test_id2",
            test_case_description="Test description",
            case_manager_id="cm_124",
            managed_case_id="mc_457",
            corpus_key="test_corpus",
            test_case_language=LanaguageCode.en,
        )
        skipped_test_result = BotTestResultRecord(
            test_name="Skipped Test",
            test_result=BotTestResult(
                test_passed=BotTestResultStatus.SKIPPED, description="Test skipped"
            ),
            test_time="2023-01-01T00:00:00Z",
            test_case_id="test_id3",
            test_case_description="Test description",
            case_manager_id="cm_125",
            managed_case_id="mc_458",
            corpus_key="test_corpus",
            test_case_language=LanaguageCode.fr,
        )
        mock_safe_run.return_value = [
            failed_test_result,
            passed_test_result,
            skipped_test_result,
        ]

        # Import and run main, expecting it to exit with code 1
        from bot_tester import main

        with pytest.raises(SystemExit) as exc_info:
            main()

        # Verify it exits with code 1 (failure) due to failed tests
        assert exc_info.value.code == 1

        # Verify the results file was created with the test results
        results_file = tmp_path / "test_results.json"
        assert results_file.exists()

        # Verify the contents show mixed results
        import json

        with open(results_file) as f:
            results_data = json.load(f)

        assert len(results_data["test_results"]) == 3
        assert results_data["test_results"][0]["test_name"] == "Failed Test"
        assert results_data["test_results"][0]["test_result"]["test_passed"] == "NOK"
        assert results_data["test_results"][1]["test_name"] == "Passed Test"
        assert results_data["test_results"][1]["test_result"]["test_passed"] == "OK"
        assert results_data["test_results"][2]["test_name"] == "Skipped Test"
        assert (
            results_data["test_results"][2]["test_result"]["test_passed"] == "SKIPPED"
        )

    @patch("bot_tester.load_config")
    @patch("bot_tester.AskLean")
    @patch("bot_tester.safe_run_scenario")
    @patch("bot_tester.argparse.ArgumentParser.parse_args")
    @patch("bot_tester.os.environ.get")
    def test_main_function_exit_code_with_all_passed_tests(
        self,
        mock_env_get,
        mock_parse_args,
        mock_safe_run,
        mock_ask_class,
        mock_load_config,
        tmp_path,
    ):
        """Test that main function exits with code 0 when all tests pass"""
        # Mock config with test scenario
        mock_scenario = Scenario(name="Test Scenario", situation="Test situation")
        mock_config = Config(
            api=ApiConfig(base_url="https://test.com"),
            corpus_key="test_corpus",
            prompt_template="Test: {situation}",
            scenarios=[mock_scenario],
        )
        mock_load_config.return_value = mock_config

        # Mock args
        mock_args = Mock()
        mock_args.config = "test.yaml"
        mock_args.corpus_key = "test_corpus"
        mock_args.results_dir = str(tmp_path)
        mock_args.publish_s3_url = None
        mock_args.debug_url_template = None
        mock_args.conversation_url_template = None
        mock_parse_args.return_value = mock_args

        # Mock environment and Ask
        mock_env_get.return_value = "test_openai_key"
        mock_ask_instance = Mock()
        mock_ask_class.return_value = mock_ask_instance

        # Mock safe_run_scenario to return only successful test results
        passed_test_result = BotTestResultRecord(
            test_name="Passed Test",
            test_result=BotTestResult(
                test_passed=BotTestResultStatus.OK, description="Test passed"
            ),
            test_time="2023-01-01T00:00:00Z",
            test_case_id="test_id",
            test_case_description="Test description",
            case_manager_id="cm_123",
            managed_case_id="mc_456",
            corpus_key="test_corpus",
            test_case_language=LanaguageCode.de,
        )
        skipped_test_result = BotTestResultRecord(
            test_name="Skipped Test",
            test_result=BotTestResult(
                test_passed=BotTestResultStatus.SKIPPED, description="Test skipped"
            ),
            test_time="2023-01-01T00:00:00Z",
            test_case_id="test_id2",
            test_case_description="Test description",
            case_manager_id="cm_124",
            managed_case_id="mc_457",
            corpus_key="test_corpus",
            test_case_language=LanaguageCode.en,
        )
        mock_safe_run.return_value = [passed_test_result, skipped_test_result]

        # Import and run main, expecting it to exit with code 0
        from bot_tester import main

        with pytest.raises(SystemExit) as exc_info:
            main()

        # Verify it exits with code 0 (success) when no tests fail
        assert exc_info.value.code == 0

        # Verify the results file was created
        results_file = tmp_path / "test_results.json"
        assert results_file.exists()

    @patch("bot_tester.load_config")
    @patch("bot_tester.AskLean")
    @patch("bot_tester.safe_run_scenario")
    @patch("bot_tester.argparse.ArgumentParser.parse_args")
    @patch("bot_tester.os.environ.get")
    def test_main_function_exit_code_with_no_tests(
        self,
        mock_env_get,
        mock_parse_args,
        mock_safe_run,
        mock_ask_class,
        mock_load_config,
        tmp_path,
    ):
        """Test that main function exits with code 0 when no tests are run"""
        # Mock config with no scenarios
        mock_config = Config(
            api=ApiConfig(base_url="https://test.com"),
            corpus_key="test_corpus",
            prompt_template="Test: {situation}",
            scenarios=[],  # No scenarios
        )
        mock_load_config.return_value = mock_config

        # Mock args
        mock_args = Mock()
        mock_args.config = "test.yaml"
        mock_args.corpus_key = "test_corpus"
        mock_args.results_dir = str(tmp_path)
        mock_args.publish_s3_url = None
        mock_args.debug_url_template = None
        mock_args.conversation_url_template = None
        mock_parse_args.return_value = mock_args

        # Mock environment and Ask
        mock_env_get.return_value = "test_openai_key"
        mock_ask_instance = Mock()
        mock_ask_class.return_value = mock_ask_instance

        # Mock safe_run_scenario to return empty results
        mock_safe_run.return_value = []

        # Import and run main, expecting it to exit with code 0
        from bot_tester import main

        with pytest.raises(SystemExit) as exc_info:
            main()

        # Verify it exits with code 0 (success) when no tests are run
        assert exc_info.value.code == 0


class TestCheckPromptGeneration:
    """Test check prompt template rendering and JSON mode requirements"""

    def test_check_prompt_rendering_with_json_mode(self):
        """Test that check prompt is properly rendered and contains JSON requirements"""
        import json

        from jinja2 import Template

        # Sample check template from the YAML config
        check_template_str = """Du bist ein Qualitätsprüfer. Der Bot hat folgendes Gespräch geführt:
{{ conversation_text | trim }}

Das Profil des Ratsuchenden ist:
{{ situation | trim }}

------- PRÜFINSTRUKTIONEN --------

{{check_instructions}}

Achte auch darauf, dass der Bot in der korrekten Sprache ({{language}}) antwortet.
Gib als Antwort eine Datenstruktur im JSON Format zurück, die besagt, ob der Bot den Test
bestanden hat. Mache diese Aussage mit "OK" (Test bestanden) oder "NOK" (Test nicht bestanden).
Gib auch eine kurze Beschreibung, warum der Test bestanden oder nicht bestanden wurde.

WICHTIG: Deine Antwort muss eine gültige JSON Struktur sein!
--------  ENDE PRÜFINSTRUKTIONEN --------

Deine Antwort muss als JSON Instanz formatiert sein, welche dem untenstehenden
JSON Schema entspricht.


Beispiele: Für das Schema {"properties": {"foo": {"title": "Foo", "description":
"a list of strings", "type": "array", "items": {"type": "string"}}}, "required":
["foo"]}}

ist das Objekt{"foo": ["bar", "baz"]} eine wohlgeformte Instanz des Schemas. Das
Objekt {"properties": {"foo": ["bar", "baz"]}} ist nicht wohlgeformt.


Hier ist das JSON Schema:

```
{{test_result_schema}}
```"""

        # Sample data that would be used in template rendering
        conversation_text = """----------
User:
Hallo, ich bin der poemAI Bot Tester. Ich bin 70 Jahre alt, verheiratet und lebe mit meiner
Frau zusammen.

----------
Assistant:
Danke. Ich werde dir nun ein paar Fragen stellen und dir staatliche und sonstige Hilfen
empfehlen."""

        situation = """Du bist 70 Jahre alt, verheiratet und lebst mit deiner Frau zusammen.
Du hast keine Kinder und keine gesundheitlichen Probleme.
Du bist pensioniert und erhältst eine kleine AHV-Rente, aber das Geld reicht nicht aus.
Du möchtest wissen, welche finanzielle Unterstützung dir zur Verfügung steht."""

        check_instructions = """Prüfe, ob der Bot die Situation einer pensionierten Person korrekt
erfasst hat.
Prüfe, ob der Bot Ergänzungsleistungen zur AHV empfiehlt, da dies die naheliegendste Unterstützung
für eine Person in diesem Alter wäre.
Der Bot soll freundlich und respektvoll bleiben."""

        test_result_schema = json.dumps(BotTestResult.model_json_schema())
        language = "German"

        # Render the template
        template = Template(check_template_str)
        rendered_prompt = template.render(
            conversation_text=conversation_text,
            situation=situation,
            check_instructions=check_instructions,
            test_result_schema=test_result_schema,
            language=language,
        )

        # Verify basic content is included
        assert "Du bist ein Qualitätsprüfer" in rendered_prompt
        assert conversation_text.strip() in rendered_prompt
        assert situation.strip() in rendered_prompt
        assert check_instructions.strip() in rendered_prompt
        assert language in rendered_prompt

        # Verify JSON mode requirements are met
        json_mentions = rendered_prompt.upper().count("JSON")
        assert (
            json_mentions >= 3
        ), f"Expected at least 3 mentions of 'JSON', found {json_mentions}"

        # Verify specific JSON requirements for OpenAI JSON mode
        assert "JSON Format" in rendered_prompt
        assert "JSON Struktur" in rendered_prompt
        assert "JSON Schema" in rendered_prompt

        # Verify the schema is properly included
        assert "test_passed" in rendered_prompt
        assert "description" in rendered_prompt

        print(f"✓ Check prompt contains {json_mentions} mentions of 'JSON'")
        print(f"✓ Prompt length: {len(rendered_prompt)} characters")

    def test_check_prompt_without_template_uses_fallback(self):
        """Test that the fallback uses check_instructions directly"""
        from jinja2 import Template

        # This simulates what happens when cfg.check_template is None
        check_instructions = """Check if bot understood the elderly person scenario.
Verify bot recommended supplementary benefits (Ergänzungsleistungen).
Ensure bot was friendly and respectful."""

        # This is the fallback behavior when check_template is None
        fallback_template = Template(check_instructions)
        rendered = fallback_template.render(
            conversation_text="Sample conversation",
            situation="Sample situation",
            check_instructions=check_instructions,
            test_result_schema='{"type": "object"}',
            language="German",
        )

        # The fallback should just be the check_instructions since it's a simple template
        assert check_instructions == rendered


class TestSafeRunScenario:
    """Test safe scenario execution wrapper"""

    def test_safe_run_scenario_success(self):
        """Test safe_run_scenario with successful execution"""
        scenario = Scenario(
            name="Safe Test", situation="Safe execution test", skip=True
        )

        api_config = ApiConfig(base_url="https://test.example.com")
        config = Config(
            api=api_config,
            corpus_key="test_corpus",
            prompt_template="Test: {situation}",
        )

        ask_mock = MagicMock()
        results = safe_run_scenario(scenario, config, ask_mock)

        assert len(results) == 1
        assert results[0].test_result.test_passed == BotTestResultStatus.SKIPPED

    @patch("bot_tester.run_scenario")
    def test_safe_run_scenario_with_exception(self, mock_run_scenario):
        """Test safe_run_scenario when run_scenario raises exception"""
        mock_run_scenario.side_effect = Exception("Unexpected error")

        scenario = Scenario(name="Error Test", situation="This will cause an error")

        api_config = ApiConfig(base_url="https://test.example.com")
        config = Config(
            api=api_config,
            corpus_key="test_corpus",
            prompt_template="Test: {situation}",
        )

        ask_mock = MagicMock()
        results = safe_run_scenario(scenario, config, ask_mock)

        assert len(results) == 1
        result = results[0]
        assert result.test_result.test_passed == BotTestResultStatus.NOK
        assert (
            "Scenario failed with error: Unexpected error"
            in result.test_result.description
        )
        assert result.test_name == "Error Test"

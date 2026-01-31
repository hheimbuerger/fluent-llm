from typing import Any, Tuple, override, Dict
from enum import Enum
from functools import cached_property
from ...usage_tracker import tracker
from ...messages import Message, AudioMessage, ImageMessage, TextMessage, AgentMessage, ToolCallMessage
from ...conversation import MessageList
from ...client_cache import get_client
import openai
import base64
from io import BytesIO
import PIL.Image
from ...exceptions import *
from ..provider import LLMProvider, LLMModel
from decimal import Decimal
from ...prompt import Prompt


class GPTModel(str, Enum):
    """User-facing GPT model names (aliases)"""
    GPT_4O_MINI = "gpt-4o-mini"
    GPT_5_MINI = "gpt-5-mini"
    GPT_AUDIO_MINI = "gpt-audio-mini"
    GPT_IMAGE_1_MINI = "gpt-image-1-mini"


class OpenAIProvider(LLMProvider):
    @cached_property
    def models(self) -> Tuple[LLMModel]:
        """Get all available models."""
        return (
            LLMModel(
                id=GPTModel.GPT_4O_MINI,
                technical_name="gpt-4o-mini-2024-07-18",
                display_name="GPT-4o mini",
                text_input=True,
                image_input=True,
                audio_input=False,
                text_output=True,
                image_output=False,
                audio_output=False,
                structured_output=True,
                supports_tools=True,
                price_per_million_text_tokens_input=Decimal("0.15"),
                price_per_million_text_tokens_output=Decimal("0.60"),
                price_per_million_image_tokens_input=Decimal("1"),      # TODO: undocumented!
                price_per_million_image_tokens_output=Decimal('NaN'),
                price_per_million_audio_tokens_input=Decimal('NaN'),
                price_per_million_audio_tokens_output=Decimal('NaN'),
                additional_pricing={},
            ),
            LLMModel(
                id=GPTModel.GPT_5_MINI,
                technical_name="gpt-5-mini-2025-08-07",
                display_name="GPT-5 mini",
                text_input=True,
                image_input=True,
                audio_input=False,
                text_output=True,
                image_output=False,
                audio_output=False,
                structured_output=True,
                supports_tools=True,
                price_per_million_text_tokens_input=Decimal("0.25"),
                price_per_million_text_tokens_output=Decimal("2.00"),
                price_per_million_image_tokens_input=Decimal("0.25"),     # TODO: undocumented!
                price_per_million_image_tokens_output=Decimal('NaN'),
                price_per_million_audio_tokens_input=Decimal('NaN'),
                price_per_million_audio_tokens_output=Decimal('NaN'),
                additional_pricing={},
            ),
            LLMModel(
                id=GPTModel.GPT_AUDIO_MINI,
                technical_name="gpt-audio-mini-2025-12-15",
                display_name="GPT Audio mini",
                text_input=True,
                image_input=False,
                audio_input=True,
                text_output=True,
                image_output=False,
                audio_output=True,
                structured_output=False,
                supports_tools=True,
                price_per_million_text_tokens_input=Decimal("0.60"),
                price_per_million_text_tokens_output=Decimal("2.40"),
                price_per_million_image_tokens_input=Decimal('NaN'),
                price_per_million_image_tokens_output=Decimal('NaN'),
                price_per_million_audio_tokens_input=Decimal("10.00"),     # TODO: undocumented!
                price_per_million_audio_tokens_output=Decimal("20.00"),    # TODO: undocumented!
                additional_pricing={},
            ),
            LLMModel(
                id=GPTModel.GPT_IMAGE_1_MINI,
                technical_name="gpt-image-1-mini",
                display_name="GPT Image 1 mini",
                text_input=True,
                image_input=True,
                audio_input=False,
                text_output=False,
                image_output=True,
                audio_output=False,
                structured_output=False,
                supports_tools=False,
                price_per_million_text_tokens_input=Decimal("2.00"),
                price_per_million_text_tokens_output=Decimal("NaN"),
                price_per_million_image_tokens_input=Decimal("2.50"),
                price_per_million_image_tokens_output=Decimal("8.00"),
                price_per_million_audio_tokens_input=Decimal('NaN'),
                price_per_million_audio_tokens_output=Decimal('NaN'),
                additional_pricing={},
            ),
        )

    def get_token_type_to_price_mapping(self) -> dict:
        """Get OpenAI-specific token type mapping.
        
        Returns:
            Dictionary mapping OpenAI token types to pricing field base names.
        """
        return {
            'input_tokens': 'price_per_million_text_tokens_input',
            'output_tokens': 'price_per_million_text_tokens_output',
            'input_tokens_details.image_tokens': 'price_per_million_image_tokens_input',
            'input_tokens_details.audio_tokens': 'price_per_million_audio_tokens_input',
            'input_tokens_details.text_tokens': 'price_per_million_text_tokens_input',
            'output_tokens_details.image_tokens': 'price_per_million_image_tokens_output',
            'output_tokens_details.audio_tokens': 'price_per_million_audio_tokens_output',
        }

    async def prompt_via_api(
        self,
        model: LLMModel,
        p: Prompt,
        **kwargs: Any
    ) -> Any:
        """
        Make an async call to the OpenAI API with the given messages and return the appropriate response.
        
        Args:
            model: The LLMModel to use for the API call
            p: Prompt containing messages and configuration
            **kwargs: Additional provider-specific arguments
        """
        # Get cached client (prevents GC issues in REPL)
        client = get_client('openai', openai.AsyncOpenAI)

        # Prepare messages - use the proper conversion method that handles tool calls
        openai_messages = self._convert_messages_to_openai_format(p.messages)

        # Handle image generation using the dedicated images API
        if p.image_out:
            # Call the images API
            response = await client.images.generate(
                model=model.technical_name,  # Use technical name for API
                prompt=p.messages.merge_all_text(),
                n=1,
                quality="low",
                size="1024x1024",
                **kwargs
            )

        elif p.audio_involved or p.has_tools:
            # Use Chat Completions API for audio or tools
            # (Responses API has different tool format that's more complex)
            api_params = {
                "model": model.technical_name,  # Use technical name for API
                "messages": openai_messages,
                "store": True,
                **kwargs,
            }
            
            # Add audio modalities if needed
            if p.audio_involved:
                api_params["modalities"] = ['text', 'audio'] if p.audio_out else ['text']
                if p.audio_out:
                    api_params["audio"] = {
                        "format": "wav",
                        "voice": "nova",    # TODO: pick voice
                    }
            
            # Add tools if present
            if p.has_tools:
                api_params["tools"] = self._convert_tools_to_api_format(p.tools, api_type="chat")
            
            response = await client.chat.completions.create(**api_params)

        # Handle non-image requests using the responses API
        else:
            api_params = {
                "model": model.technical_name,  # Use technical name for API
                "input": openai_messages,
                **kwargs,
            }
            
            # Add tools if present (for responses API)
            if p.has_tools:
                api_params["tools"] = self._convert_tools_to_api_format(p.tools, api_type="responses")
            
            if p.structured_out:
                # For structured output, ensure we get JSON
                api_params["text_format"] = p.expect_type
                response = await client.responses.parse(**api_params)
            else:
                response = await client.responses.create(**api_params)

        # Track API usage - pass the entire response object
        # Note: Image API doesn't return usage data
        if hasattr(response, 'usage') and response.usage is not None:
            final_model = getattr(response, 'model', model.technical_name)
            tracker.track_usage(self, final_model, response.usage)

        # Check response status and finish_reason of the different APIs
        if isinstance(response, openai.types.responses.response.Response):   # Responses API
            status = response.status
            finish_reason = None   # Responses API doesn't have a finish_reason field
            # Check if there are tool calls in the output
            has_tool_calls = (hasattr(response, 'output') and 
                            response.output and 
                            any(item.type == 'function_call' for item in response.output))
        elif isinstance(response, openai.types.images_response.ImagesResponse):   # Image API
            status = None   # the ImagesResponse has no status or reason at all
            finish_reason = None
            has_tool_calls = False
        elif isinstance(response, openai.types.chat.chat_completion.ChatCompletion):   # Chat Completions API
            status = None
            finish_reason = (response.choices[0].finish_reason if len(response.choices) > 0 else None)
            has_tool_calls = (finish_reason == "tool_calls")
        else:
            raise NotImplementedError('Unexpected response type')

        # Verify finish_reason – only 'stop' and 'tool_calls' are considered success.
        if finish_reason is not None and finish_reason not in ("stop", "tool_calls"):
            if finish_reason == "length":
                raise MaxTokensExceededError(
                    provider="OpenAI",
                    message="Generation stopped due to length; continuation not implemented."
                )
            raise RuntimeError(f"OpenAI API returned unexpected finish_reason: {finish_reason!r}")
        if status is not None and status != 'completed':
            error_msg = f"API call failed with status: {status}"
            if hasattr(response, 'error'):
                error_msg += f" - {response.error}"
            raise RuntimeError(error_msg)

        # Handle tool calls if present
        if has_tool_calls:
            return self._handle_tool_calls_response(response, p)

        # if every check passed, we can now extract and convert the result
        return self._extract_result_from_response(response, p)

    def _extract_result_from_response(
        self,
        response: Any,   # TODO: figure out correct canonical types here: Response API + Chat Completion API + Image API
        p: Prompt,
    ) -> Any:
        """
        Extract the result from the OpenAI response based on the expected type.

        Args:
            response: The OpenAI response object
            expect_type: The expected type of the response

        Returns:
            The extracted result from the response
        """
        # handle TEXT output
        if p.text_out:
            # The Chat Completions API returns a list of choices, each with a message
            if isinstance(response, openai.types.chat.chat_completion.ChatCompletion):
                assert len(response.choices) == 1
                return response.choices[0].message.content
            else:
                return response.output_text

        # handle JSON/structured output
        if p.structured_out:
            # Check for refusal in the response
            if hasattr(response, 'refusal') and response.refusal is not None:
                raise LLMRefusalError(str(response.refusal))

            if not hasattr(response, 'output_parsed') or response.output_parsed is None:
                raise ValueError("No structured output found in the response")

            return response.output_parsed

        # handle IMAGE output
        if p.image_out:
            if not hasattr(response, 'data') or not response.data:
                raise ValueError("No data in response for image generation")

            # The output should contain the image generation call
            if hasattr(response, 'data') and len(response.data) == 1:
                image_output = response.data[0].b64_json
                image_data = base64.b64decode(image_output)
                # Convert base64 to Pillow Image
                return PIL.Image.open(BytesIO(image_data))

        # handle AUDIO output
        elif p.audio_out:
            if not hasattr(response, 'choices') or not response.choices:
                raise ValueError("No choices in response for audio generation")

            choices = response.choices
            if not len(choices) > 0 or not hasattr(choices[0], 'message') or not choices[0].message:
                raise ValueError("No message in response for audio generation")

            message = choices[0].message
            if not hasattr(message, 'audio') or not message.audio:
                raise ValueError("No audio in response for audio generation")

            audio_data = base64.b64decode(message.audio.data)
            return (message.audio.transcript, audio_data)

        raise NotImplementedError("The requested response type is not supported yet in call_llm_api.")

    def _convert_tools_to_api_format(self, tools: list, api_type: str = "chat") -> list:
        """Convert Tool objects to OpenAI API format.
        
        Args:
            tools: List of Tool objects
            api_type: Either "chat" for Chat Completions API or "responses" for Responses API
        """
        api_tools = []
        
        if api_type == "responses":
            # Responses API expects type + direct properties
            for tool in tools:
                api_tools.append({
                    "type": "function",
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.schema
                })
        else:
            # Chat Completions API format (nested under "function")
            for tool in tools:
                api_tools.append({
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.schema
                    }
                })
        
        return api_tools

    def _handle_tool_calls_response(self, response, p: Prompt) -> dict:
        """Handle a tool calls response from OpenAI.
        
        Returns a dict with tool calls for the conversation generator to process.
        """
        # Extract tool calls from response
        tool_calls = []
        text_content = ""
        
        if isinstance(response, openai.types.chat.chat_completion.ChatCompletion):
            # Chat Completions API format
            if response.choices and len(response.choices) > 0:
                message = response.choices[0].message
                
                # Get any text content
                if message.content:
                    text_content = message.content
                
                # Get tool calls
                if message.tool_calls:
                    for tool_call in message.tool_calls:
                        import json
                        tool_calls.append({
                            "id": tool_call.id,
                            "name": tool_call.function.name,
                            "arguments": json.loads(tool_call.function.arguments)
                        })
        elif isinstance(response, openai.types.responses.response.Response):
            # Responses API format - tool calls are in response.output
            if hasattr(response, 'output') and response.output:
                import json
                for item in response.output:
                    if item.type == 'function_call':
                        tool_calls.append({
                            "id": item.call_id,
                            "name": item.name,
                            "arguments": json.loads(item.arguments)
                        })
            # Get any text content from output_text
            if hasattr(response, 'output_text') and response.output_text:
                text_content = response.output_text
        
        if not tool_calls:
            raise RuntimeError("Expected tool calls in response, but found none")
        
        return {
            'text': text_content,
            'tool_calls': tool_calls
        }

    def _convert_messages_to_openai_format(self, messages: MessageList) -> list:
        """Convert MessageList to OpenAI API format, handling tool calls properly.
        
        OpenAI requires tool calls and results to be in separate messages:
        1. Assistant message with tool_calls
        2. Tool message with the result
        """
        openai_messages = []
        
        for msg in messages:
            if isinstance(msg, TextMessage) or isinstance(msg, AgentMessage):
                openai_messages.append({
                    "role": msg.role.value,
                    "content": msg.content
                })
            
            elif isinstance(msg, AudioMessage):
                openai_messages.append({
                    "role": msg.role.value,
                    "content": [
                        {"type": "input_audio",
                         "input_audio": {
                            "data": msg.content_b64,
                            "format": "mp3"
                         }}
                    ]
                })
            
            elif isinstance(msg, ImageMessage):
                openai_messages.append({
                    "role": msg.role.value,
                    "content": [
                        {"type": "input_image", "image_url": msg.base64_data_url}
                    ]
                })
            
            elif isinstance(msg, ToolCallMessage):
                # For OpenAI, we need to split tool calls into two messages:
                # 1. Assistant message with tool_calls
                import json
                assistant_msg = {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": msg.tool_call_id,
                            "type": "function",
                            "function": {
                                "name": msg.tool_name,
                                "arguments": json.dumps(msg.arguments)
                            }
                        }
                    ]
                }
                
                # Add content if present
                if msg.message:
                    assistant_msg["content"] = msg.message
                
                openai_messages.append(assistant_msg)
                
                # 2. Tool message with the result
                result_content = str(msg.result) if msg.result is not None else str(msg.error)
                openai_messages.append({
                    "role": "tool",
                    "tool_call_id": msg.tool_call_id,
                    "content": result_content
                })
            
            else:
                raise ValueError(f"Unsupported message type: {type(msg).__name__}")
        
        return openai_messages



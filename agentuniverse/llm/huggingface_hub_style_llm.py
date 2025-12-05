# !/usr/bin/env python3
# -*- coding:utf-8 -*-

__auther__ = "zhouxiunign.zxn@antgroup.com"

from typing import Any, Optional, AsyncIterator, Iterator, Union, Iterable

import tiktoken
from huggingface_hub import InferenceClient, AsyncInferenceClient, ChatCompletionStreamOutput
from langchain_community.llms.huggingface_endpoint import HuggingFaceEndpoint
from langchain_core.language_models.base import BaseLanguageModel
from openai import OpenAI, AsyncOpenAI

from agentuniverse.base.config.component_configer.configers.llm_configer import LLMConfiger
from agentuniverse.base.util.env_util import get_from_env
from agentuniverse.base.util.system_util import process_yaml_func
from agentuniverse.llm.hugginface_hub_langchain_instance import HuggingfaceHubLangChainInstance
from agentuniverse.llm.llm import LLM, LLMOutput
from agentuniverse.llm.openai_style_langchain_instance import LangchainOpenAIStyleInstance


class HuggingfaceHubStyleLLM(LLM):
    """This is a wrapper around the HuggingfaceHub API that implements a chat interface for the LLM.

    It uses the `chat` endpoint of the HuggingfaceHub API.
    It also supports using the `completion` endpoint instead of the `chat` endpoint.
    It supports both sync and async modes.

    Attributes:
        api_key (Optional[str]): The API key to use for authentication.
        api_base (Optional[str]): The base URL to use for the API requests.
    """

    api_key: Optional[str] = None
    model: Optional[str] = None
    provider: Optional[str] = "auto"
    ext_params: Optional[dict] = {}
    def _new_client(self):
        """Initialize the openai client."""
        if self.client is not None:
            return self.client
        return InferenceClient(
            api_key=self.api_key,
            model=self.model,
            timeout=self.request_timeout,
            provider=self.provider,
            **({}),
        )

    def _new_async_client(self):
        """Initialize the openai async client."""
        if self.async_client is not None:
            return self.async_client
        return AsyncInferenceClient(
            api_key=self.api_key,
            model=self.model,
            timeout=self.request_timeout,
            provider=self.provider,
            **(self.client_args or {}),
        )

    def _call(self, messages: list, **kwargs: Any) -> Union[LLMOutput, Iterator[LLMOutput]]:
        """Run the HuggingfaceHub LLM.

        Args:
            messages (list): The messages to send to the LLM.
            **kwargs: Arbitrary keyword arguments.
        """
        streaming = kwargs.pop("streaming") if "streaming" in kwargs else self.streaming
        if 'stream' in kwargs:
            streaming = kwargs.pop('stream')
        ext_params = self.ext_params.copy()
        extra_body = kwargs.pop("extra_body", {})
        ext_params = {**ext_params, **extra_body}
        if streaming and "stream_options" not in ext_params:
            ext_params["stream_options"] = {
                "include_usage": True
            }
        self.client = self._new_client()
        client = self.client
        chat_completion_output = client.chat_completion(
            messages=messages,
            model=kwargs.pop('model', self.model),
            temperature=kwargs.pop('temperature', self.temperature),
            stream=kwargs.pop('stream', streaming),
            max_tokens=kwargs.pop('max_tokens', self.max_tokens),
            extra_body=ext_params,
            **kwargs,
        )
        if not streaming:
            text = chat_completion_output.choices[0].message.content
            return LLMOutput(text=text, raw=chat_completion_output.model_dump())
        return self.generate_stream_result(chat_completion_output)

    async def _acall(self, messages: list, **kwargs: Any) -> Union[LLMOutput, AsyncIterator[LLMOutput]]:
        """Asynchronously run the OpenAI LLM.

        Args:
            messages (list): The messages to send to the LLM.
            **kwargs: Arbitrary keyword arguments.
        """
        streaming = kwargs.pop("streaming") if "streaming" in kwargs else self.streaming
        if 'stream' in kwargs:
            streaming = kwargs.pop('stream')
        self.async_client: AsyncInferenceClient = self._new_async_client()
        async_client = self.async_client

        extra_body = kwargs.pop("extra_body", {})
        chat_completion = await async_client.chat.completions.create(
            messages=messages,
            model=kwargs.pop('model', self.model_name),
            temperature=kwargs.pop('temperature', self.temperature),
            stream=kwargs.pop('stream', streaming),
            max_tokens=kwargs.pop('max_tokens', self.max_tokens),
            extra_body=extra_body,
            **kwargs,
        )
        if not streaming:
            text = chat_completion.choices[0].message.content
            return LLMOutput(text=text, raw=chat_completion.model_dump())
        return self.agenerate_stream_result(chat_completion)

    def as_langchain(self) -> BaseLanguageModel:
        """Convert the AgentUniverse(AU) openai llm class to the langchain openai llm class."""
        self.init_channel()
        if self._channel_instance:
            return self._channel_instance.as_langchain()
        return HuggingfaceHubLangChainInstance(self)

    def set_by_agent_model(self, **kwargs) -> None:
        """ Assign values of parameters to the OpenAILLM model in the agent configuration."""
        copied_obj = super().set_by_agent_model(**kwargs)
        if 'api_key' in kwargs and kwargs['api_key']:
            copied_obj.api_key = kwargs['api_key']
        if 'model' in kwargs and kwargs['model']:
            copied_obj.model = kwargs['model']
        if 'provider' in kwargs and kwargs['provider']:
            copied_obj.provider = kwargs['provider']
        return copied_obj

    @staticmethod
    def parse_result(chunk: ChatCompletionStreamOutput):
        """Generate the result of the stream."""
        chat_completion = chunk
        if not isinstance(chunk, dict):
            chunk = chunk.dict()
        if len(chunk.choices) == 0:
            return LLMOutput(text="", raw=chat_completion.model_dump())
        choice = chunk.choices[0]
        message = choice.delta
        text = message.content
        if text is None:
            text = ""
        return LLMOutput(text=text, raw=chat_completion.model_dump())

    def generate_stream_result(self, stream: Iterable[ChatCompletionStreamOutput]):
        """Generate the result of the stream."""
        for chunk in stream:
            llm_output = self.parse_result(chunk)
            if llm_output:
                yield llm_output

    async def agenerate_stream_result(self, stream: AsyncIterator) -> AsyncIterator[LLMOutput]:
        """Generate the result of the stream."""
        async for chunk in stream:
            llm_output = self.parse_result(chunk)
            if llm_output:
                yield llm_output

    def initialize_by_component_configer(self, component_configer: LLMConfiger) -> 'LLM':
        if 'model' in component_configer.configer.value:
            model = component_configer.configer.value.get('model')
            self.model = process_yaml_func(model, component_configer.yaml_func_instance)
        elif 'model_env' in component_configer.configer.value:
            self.model = get_from_env(component_configer.configer.value.get('model_env'))
        if 'api_key' in component_configer.configer.value:
            api_key = component_configer.configer.value.get('api_key')
            self.api_key = process_yaml_func(api_key, component_configer.yaml_func_instance)
        elif 'api_key_env' in component_configer.configer.value:
            self.api_key = get_from_env(component_configer.configer.value.get('api_key_env'))
        if 'provider' in component_configer.configer.value:
            provider = component_configer.configer.value.get('proxy')
            self.provider = process_yaml_func(provider, component_configer.yaml_func_instance)

        return super().initialize_by_component_configer(component_configer)

    def get_num_tokens(self, text: str) -> int:
        """Get the number of tokens present in the text.

        Useful for checking if an input will fit in an openai model's context window.

        Args:
            text: The string input to tokenize.

        Returns:
            The integer number of tokens in the text.
        """
        try:
            encoding = tiktoken.encoding_for_model(self.model_name)
        except KeyError:
            encoding = tiktoken.get_encoding("cl100k_base")
        return len(encoding.encode(text))

    def max_context_length(self) -> int:
        """Return the maximum length of the context."""
        if super().max_context_length():
            return super().max_context_length()

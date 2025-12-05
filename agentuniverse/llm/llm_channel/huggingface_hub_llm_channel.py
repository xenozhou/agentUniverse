# !/usr/bin/env python3
# -*- coding:utf-8 -*-

# @Time    : 2024/10/15 16:37
# @Author  : wangchongshi
# @Email   : wangchongshi.wcs@antgroup.com
# @FileName: qianfan_llm_channel.py
from typing import Optional

from langchain_core.language_models import BaseLanguageModel

from agentuniverse.base.config.component_configer.component_configer import ComponentConfiger
from agentuniverse.llm.hugginface_hub_langchain_instance import HuggingfaceHubLangChainInstance
from agentuniverse.llm.llm_channel.llm_channel import LLMChannel


class HuggingfaceHubLLMChannel(LLMChannel):
    channel_api_base: Optional[str] = "https://qianfan.baidubce.com/v2/"

    def _initialize_by_component_configer(self, component_configer: ComponentConfiger) -> 'HuggingfaceHubLLMChannel':
        super()._initialize_by_component_configer(component_configer)
        return self

    def as_langchain(self) -> BaseLanguageModel:
        return HuggingfaceHubLangChainInstance(llm=self.llm)
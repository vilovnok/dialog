# Хорошо! Теперь мы обновили context_builder.py и теперь можем сами регулировать какое количество сообщений до и после целевого сообщения будет восприниматься моделью. 
import json
import re
from typing import Protocol

from classifier.llm import GigaChatClient
from classifier.schemas import (
    DialogContext,
    SpamResult,
    CorrectResult,
    CategoryResult,
)

from classifier.prompts.classify_agent import (
    system_prompt_1 as system_prompt_agent
)
from classifier.prompts.check_correct import (
    system_prompt_3 as system_prompt_correct,
)
from classifier.prompts.classify_special import (
    system_prompt as system_prompt_special
)
from classifier.prompts.check_spam import (
    system_prompt as system_prompt_spam
)



from classifier.categories import (
    AGENT_CATEGORIES,
    SPECIAL_CATEGORIES,
    OTHER_CATEGORY,
    AGENT_CATEGORIES_WITH_DESCRIPTIONS,
    SPECIAL_CATEGORIES_WITH_DESCRIPTIONS,
)


agent_categories_with_descriptions = json.dumps(
    AGENT_CATEGORIES_WITH_DESCRIPTIONS,
    ensure_ascii=False,
    indent=2,
)

special_categories_with_descriptions = json.dumps(
    SPECIAL_CATEGORIES_WITH_DESCRIPTIONS,
    ensure_ascii=False,
    indent=2,
)


class DecisionModel(Protocol):

    def check_spam(
        self,
        context: DialogContext,
    ) -> SpamResult:
        ...

    def check_correct(
        self,
        context: DialogContext,
    ) -> CorrectResult:
        ...

    def classify_agent(
        self,
        context: DialogContext,
    ) -> CategoryResult:
        ...

    def classify_special(
        self,
        context: DialogContext,
    ) -> CategoryResult:
        ...



class GigaChatDecisionModel:

    def __init__(self, client: GigaChatClient):
        self.client = client

    # --------------------------------------------------
    # SPAM CHECK
    # --------------------------------------------------
    def check_spam(
        self,
        context: DialogContext,
    ) -> SpamResult:

        user_prompt = self._serialize_spam_context(context)
        result = self._invoke_json(
            system_prompt_spam,
            user_prompt,
        )

        return SpamResult.model_validate(result)

    # --------------------------------------------------
    # CORRECT CHECK
    # --------------------------------------------------
    def check_correct(
        self,
        context: DialogContext,
    ) -> CorrectResult:
        
        user_prompt = self._serialize_correct_context(context)
        result = self._invoke_json(
            system_prompt_correct,
            user_prompt,
        )

        # TODO: Временно добавляем category_group = "no" для корректной работы с устаревшими моделями.
        result['category_group'] = "no"
        # if result['group'] == "unknown":
        #     result['category_group'] = "no"
        # else:
        #     result['category_group'] = result['group']
        # result['category_group'] = "no"
        # result['category_group'] = result['group']

        return CorrectResult.model_validate(result)

    # --------------------------------------------------
    # CATEGORY CLASSIFICATION
    # --------------------------------------------------

    def classify_agent(
        self,
        context: DialogContext,
    ) -> CategoryResult:
        
        user_prompt = self._serialize_category_context(context)

        result = self._invoke_json(
            system_prompt_agent,
            user_prompt,
        )

        return CategoryResult.model_validate(result)


    def classify_special(
        self,
        context: DialogContext,
    ) -> CategoryResult:

        user_prompt = self._serialize_category_context(context)
        result = self._invoke_json(
            system_prompt_special,
            user_prompt,
        )

        return CategoryResult.model_validate(result)


    # --------------------------------------------------
    # COMMON METHODS
    # --------------------------------------------------
    @staticmethod
    def _serialize_context(
        context: DialogContext,
    ) -> str:
        return context.model_dump_json(
            indent=2,
            exclude_none=True,
        )

    def _invoke_json(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> dict:

        response = self.client.invoke(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )

        return self._parse_json(response)


    @staticmethod
    def _serialize_spam_context(
        context: DialogContext,
    ) -> str:

        def serialize_message(
            message,
            is_target: bool = False,
        ) -> dict:

            result = {
                "message_id": message.message_id,
                "text": message.text,
                "source": message.source,
            }

            if is_target:
                result["is_target"] = True

            return result

        payload = {
            "history_before_target": [
                serialize_message(message)
                for message in context.history_before_target
            ],
            "target_message": serialize_message(
                context.target_message,
                is_target=True,
            ),
            "history_after_target": [
                serialize_message(message)
                for message in context.history_after_target
            ],
        }

        return json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
        )

    # TODO: сравниваем
    # @staticmethod
    # def _serialize_correct_context(
    #     context: DialogContext,
    # ) -> str:

    #     def serialize_message(
    #         message,
    #         is_target: bool = False,
    #     ) -> dict:

    #         result = {
    #             "message_id": message.message_id,
    #             "text": message.text,
    #             "source": message.source,
    #         }

    #         if is_target:
    #             result["is_target"] = True

    #         return result

    #     payload = {
    #         "history_before_target": [
    #             serialize_message(message)
    #             for message in context.history_before_target
    #         ],
    #         "target_message": serialize_message(
    #             context.target_message,
    #             is_target=True,
    #         ),
    #         "history_after_target": [
    #             serialize_message(message)
    #             for message in context.history_after_target
    #         ],
    #     }

    #     return json.dumps(
    #         payload,
    #         ensure_ascii=False,
    #         indent=2,
    #     )
    @staticmethod
    def _serialize_correct_context(
        context: DialogContext,
    ) -> str:
        messages = [
            *context.history_before_target,
            context.target_message,
            *context.history_after_target,
        ]

        lines = ["Диалог:", ""]

        for message in messages:
            lines.extend([
                f"message_id: {message.message_id}",
                f"source: {message.source}",
                f"text: {message.text}",
            ])

            if message is context.target_message:
                lines.append("is_target: True")

            lines.append("")

        return "\n".join(lines).rstrip()


    @staticmethod
    def _serialize_category_context(context: DialogContext) -> str:
        def serialize_message(message, is_target: bool = False) -> dict:
            result = {
                "message_id": message.message_id,
                "text": message.text,
                "source": message.source,
            }

            if is_target:
                result["is_target"] = True

            return result

        payload = {
            "history_before_target": [
                serialize_message(message)
                for message in context.history_before_target
            ],
            "target_message": serialize_message(
                context.target_message,
                is_target=True,
            ),
            "history_after_target": [
                serialize_message(message)
                for message in context.history_after_target
            ],
        }

        return json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
        )


    @staticmethod
    def _parse_json(response: str) -> dict:

        text = response.strip()

        # Удаляем Markdown-обёртку, если модель её добавила.
        text = re.sub(
            r"^```(?:json)?\s*",
            "",
            text,
        )
        text = re.sub(
            r"\s*```$",
            "",
            text,
        )

        try:
            result = json.loads(text)

        except json.JSONDecodeError:
            match = re.search(
                r"\{.*\}",
                text,
                re.DOTALL,
            )

            if match is None:
                raise ValueError(
                    f"Модель вернула некорректный JSON: {response}"
                )

            result = json.loads(match.group())

        if not isinstance(result, dict):
            raise ValueError(
                "Ожидался JSON-объект от модели."
            )

        return result

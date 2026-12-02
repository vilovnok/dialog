
from classifier.schemas import DialogContext


def check_file(context: DialogContext) -> bool:
    """
    Проверяет, относится ли обращение к категории «Файл».

    Условия:
    1. Текст целевого сообщения равен "-".
    2. Среди последующих сообщений CLIENT до первого EMPLOYEE
       встречается сообщение с текстом "-".

    Возвращает:
        True  — категория «Файл».
        False — категория «Файл» не определена.
    """

    if context.target_message.text == "-":
        return True

    for message in context.history_after_target:

        if message.source == "EMPLOYEE":
            break

        if message.source == "CLIENT" and message.text == "-":
            return True

    return False

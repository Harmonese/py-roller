"""Actionable failures; their standard exception bases keep protocol codes stable."""


class ActionableError:
    def __init__(self, message, *, kind, hint):
        super().__init__(message)
        self.kind = kind
        self.hint = hint


class InvalidInput(ActionableError, ValueError):
    pass


class MissingResource(ActionableError, FileNotFoundError):
    pass


class MissingDependency(ActionableError, ImportError):
    pass


class OperationFailed(ActionableError, RuntimeError):
    pass

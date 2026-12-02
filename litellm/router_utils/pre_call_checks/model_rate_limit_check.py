"""Deprecated: router-core enforces ``enforce_model_rate_limits``."""

import warnings

from litellm.integrations.custom_logger import CustomLogger


class ModelRateLimitingCheck(CustomLogger):
    """Does nothing. List ``enforce_model_rate_limits`` in ``router_settings.optional_pre_call_checks``
    and router-core enforces tpm, rpm, tpd, rpd, itpm and otpm."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__()
        warnings.warn(
            "ModelRateLimitingCheck is deprecated and does nothing. router-core enforces the deployment rate limits "
            "when router_settings.optional_pre_call_checks lists enforce_model_rate_limits.",
            DeprecationWarning,
            stacklevel=2,
        )

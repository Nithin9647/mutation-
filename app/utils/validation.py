# app/utils/validation.py
import logging
# NOTE: the schemas package lives one level **above** utils,
# so we must go up one level with ".."
from ..schemas.page_output import PageOutput

log = logging.getLogger(__name__)

def validate_page_output(page_output: PageOutput) -> None:
    """
    Run Pydantic validation on a PageOutput instance.
    Raises ValidationError if the object does not conform to the schema.
    """
    try:
        PageOutput.model_validate(page_output.model_dump())
    except Exception as exc:   # ValidationError is a subclass of Exception
        log.error(f"PageOutput validation error: {exc}")
        raise

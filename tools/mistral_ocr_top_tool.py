import json
from typing import Any, Generator, Optional, Literal
from urllib.parse import urlparse
from dify_plugin.file.file import File
import base64
from mistralai.client import Mistral
from dify_plugin import Tool, ToolProvider
from dify_plugin.entities.tool import ToolInvokeMessage
import logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
class MistralOCRToolProvider(ToolProvider):
    pass


class MistralOCRTool(Tool):
    def _get_client(self) -> Mistral:
        api_key = self.runtime.credentials.get('mistral_api_key', '')
        if not api_key:
            raise Exception("Mistral API Key is missing in credentials")
        return Mistral(api_key=api_key)

    def _get_document_type(self, file: File) -> Literal["document_url", "image_url"]:
        if file.mime_type is not None:
            if file.mime_type.startswith("image/"):
                return "image_url"
            else:
                return "document_url"
        elif file.extension in [".pdf", ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx"]:
            return "document_url"
        else:
            return "image_url"

    def _invoke(
        self, tool_parameters: dict[str, Any]
    ) -> Generator[ToolInvokeMessage, None, None]:
        file_input = tool_parameters.get("file_path", None)
        document_url_param = tool_parameters.get("document_url", None)

        # If file_input is a string (URL), treat it as document_url instead
        if isinstance(file_input, str) and file_input.strip():
            if not document_url_param:
                document_url_param = file_input.strip()
            file_input = None

        if not file_input and not document_url_param:
            yield self.create_text_message("Please provide a valid file or document URL")
            return
        
        pages = None
        pages_param = tool_parameters.get("pages", None)
        if isinstance(pages_param, str) and pages_param.strip():
            try:
                result_pages = []
                for part in pages_param.split(","):
                    part = part.strip()
                    if "-" in part:
                        start, end = map(int, part.split("-"))
                        result_pages.extend(range(start, end + 1))
                    elif part:
                        result_pages.append(int(part))
                pages = result_pages if result_pages else None
            except ValueError:
                pass
        elif isinstance(pages_param, (int, float)):
            pages = [int(pages_param)]

        # A page spec that is missing, empty, or resolves to only page 0
        # means "no pages specified" -> process all pages.
        if pages and all(p == 0 for p in pages):
            pages = None
        
        image_limit = tool_parameters.get("image_limit", None)
        image_min_size = tool_parameters.get("image_min_size", None)
        model = tool_parameters.get("mistral_model", "mistral-ocr-4-0")

        extract_header = tool_parameters.get("extract_header", False)
        extract_footer = tool_parameters.get("extract_footer", False)
        table_format = tool_parameters.get("table_format", None)
        confidence_scores_granularity = tool_parameters.get("confidence_scores_granularity", None)

        try:
            client = self._get_client()
            
            if document_url_param:
                logger.info(f"Processing document URL: {document_url_param}")
                # Parse URL to get the path without query parameters for extension detection
                parsed_url = urlparse(document_url_param)
                url_path_lower = parsed_url.path.lower()
                if any(url_path_lower.endswith(ext) for ext in [".png", ".jpg", ".jpeg", ".webp", ".avif", ".gif", ".bmp", ".tiff", ".tif", ".svg"]):
                    document = {
                        "type": "image_url",
                        "image_url": document_url_param
                    }
                else:
                    document = {
                        "type": "document_url",
                        "document_url": document_url_param
                    }
            else:
                logger.info(f"Processing file: {file_input}")
                doc_type = self._get_document_type(file_input)
                base64_data = base64.b64encode(file_input.blob).decode("utf-8")
                mime_type = file_input.mime_type or ("application/pdf" if doc_type == "document_url" else "image/jpeg")
                data_url = f"data:{mime_type};base64,{base64_data}"
                
                if doc_type == "document_url":
                    document = {
                        "type": "document_url",
                        "document_url": data_url
                    }
                else:
                    document = {
                        "type": "image_url",
                        "image_url": data_url
                    }

            # Call OCR process using the SDK
            ocr_kwargs: dict[str, Any] = {}
            if table_format:
                ocr_kwargs["table_format"] = table_format
            if confidence_scores_granularity:
                ocr_kwargs["confidence_scores_granularity"] = confidence_scores_granularity

            ocr_response = client.ocr.process(
                model=model,
                document=document,
                pages=pages,
                image_limit=image_limit,
                image_min_size=image_min_size,
                extract_header=bool(extract_header),
                extract_footer=bool(extract_footer),
                **ocr_kwargs
            )

            # Convert the Pydantic model response to a dictionary
            yield self.create_json_message(ocr_response.model_dump())
        except Exception as e:
            yield self.create_text_message(f"Mistral OCR SDK error: {str(e)}")
            
import json
from typing import Any, Generator, Optional, Literal
from dify_plugin.file.file import File
import base64
from mistralai import Mistral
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
        
        image_limit = tool_parameters.get("image_limit", None)
        image_min_size = tool_parameters.get("image_min_size", None)
        model = tool_parameters.get("mistral_model", "mistral-ocr-latest")

        try:
            client = self._get_client()
            
            if document_url_param:
                logger.info(f"Processing document URL: {document_url_param}")
                # Determine type based on extension if possible
                url_lower = document_url_param.lower()
                if any(url_lower.endswith(ext) for ext in [".png", ".jpg", ".jpeg", ".webp", ".avif"]):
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
            ocr_response = client.ocr.process(
                model=model,
                document=document,
                pages=pages,
                image_limit=image_limit,
                image_min_size=image_min_size
            )

            # Convert the Pydantic model response to a dictionary
            yield self.create_json_message(ocr_response.model_dump())
        except Exception as e:
            yield self.create_text_message(f"Mistral OCR SDK error: {str(e)}")
            
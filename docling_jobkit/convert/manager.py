import hashlib
import json
import logging
import re
import sys
import threading
from collections.abc import Iterable, Iterator, Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Literal, Optional, Type, TypedDict, Union

from pydantic import BaseModel, Field, model_validator

from docling.backend.docling_parse_backend import (
    DoclingParseDocumentBackend,
    ThreadedDoclingParseDocumentBackend,
)
from docling.backend.pdf_backend import PdfDocumentBackend
from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend
from docling.datamodel import asr_model_specs, vlm_model_specs
from docling.datamodel.backend_options import EpubBackendOptions, HTMLBackendOptions
from docling.datamodel.base_models import DocumentStream, InputFormat
from docling.datamodel.chart_extraction_options import ChartExtractionVlmEngineOptions
from docling.datamodel.document import ConversionResult
from docling.datamodel.picture_classification_options import (
    DocumentPictureClassifierOptions,
)
from docling.datamodel.pipeline_options import (
    CodeFormulaVlmOptions,
    OcrOptions,
    PdfBackend,
    PdfPipelineOptions,
    PictureDescriptionApiOptions,
    PictureDescriptionVlmEngineOptions,
    PictureDescriptionVlmOptions,
    ProcessingPipeline,
    TableFormerMode,
    TableStructureOptions,
    VideoPipelineOptions,
    VlmConvertOptions,
    VlmPipelineOptions,
    normalize_pdf_backend,
)
from docling.datamodel.pipeline_options_asr_model import ApiAsrOptions
from docling.datamodel.pipeline_options_vlm_model import ApiVlmOptions, InlineVlmOptions
from docling.datamodel.progress import ProgressCallback
from docling.datamodel.service.chunking import (
    ChunkingOptionType,
    HierarchicalChunkerOptions,
    HybridChunkerOptions,
)
from docling.datamodel.service.options import ConvertDocumentsOptions
from docling.datamodel.vlm_engine_options import (
    ApiVlmEngineOptions,
    AutoInlineVlmEngineOptions,
    BaseVlmEngineOptions,
    MlxVlmEngineOptions,
    TransformersVlmEngineOptions,
    VllmVlmEngineOptions,
)
from docling.document_converter import (
    DocumentConverter,
    EpubFormatOption,
    ExcelFormatOption,
    FormatOption,
    HTMLFormatOption,
    ImageFormatOption,
    OdpFormatOption,
    OdsFormatOption,
    OdtFormatOption,
    PdfFormatOption,
    PowerpointFormatOption,
    VideoFormatOption,
    WordFormatOption,
)
from docling.models.factories import (
    get_layout_factory,
    get_ocr_factory,
    get_table_structure_factory,
)

# Note: PictureClassificationFactory will be imported when available in docling
# from docling.backend.picture_classification_factory import PictureClassificationFactory
from docling.models.inference_engines.vlm.base import VlmEngineType
from docling.pipeline.vlm_pipeline import VlmPipeline
from docling.utils.video_frame_sampling import VideoFrameSamplingMode

from docling_jobkit.convert.export import _inject_inline_timestamps
from docling_jobkit.datamodel.convert import normalize_page_range
from docling_jobkit.public_errors import PipelineInitializationError

_log = logging.getLogger(__name__)

# Chunking presets defined in jobkit
CHUNKING_PRESET_GRANITE_EMBEDDING_278M = "granite_embedding_278m"
CHUNKING_PRESET_MULTILINGUAL_E5_LARGE = "multilingual_e5_large"
CHUNKING_PRESET_MINILM_L6 = "minilm_l6"
CHUNKING_PRESET_HIERARCHICAL = "hierarchical"

CHUNKING_PRESETS: dict[str, HybridChunkerOptions | HierarchicalChunkerOptions] = {
    CHUNKING_PRESET_GRANITE_EMBEDDING_278M: HybridChunkerOptions(
        tokenizer="ibm-granite/granite-embedding-278m-multilingual"
    ),
    CHUNKING_PRESET_MULTILINGUAL_E5_LARGE: HybridChunkerOptions(
        tokenizer="intfloat/multilingual-e5-large"
    ),
    CHUNKING_PRESET_MINILM_L6: HybridChunkerOptions(
        tokenizer="sentence-transformers/all-MiniLM-L6-v2"
    ),
    CHUNKING_PRESET_HIERARCHICAL: HierarchicalChunkerOptions(),
}

DEFAULT_CHUNKING_PRESET = CHUNKING_PRESET_GRANITE_EMBEDDING_278M


# Type definitions for preset registries
class DoclingPresetInfo(TypedDict):
    """Info for a Docling built-in preset."""

    source: Literal["docling"]
    preset_id: str


class VlmCustomPresetInfo(TypedDict):
    """Info for a custom VLM preset."""

    source: Literal["custom"]
    options: VlmConvertOptions


class PictureDescriptionCustomPresetInfo(TypedDict):
    """Info for a custom picture description preset."""

    source: Literal["custom"]
    options: PictureDescriptionVlmOptions


class CodeFormulaCustomPresetInfo(TypedDict):
    """Info for a custom code/formula preset."""

    source: Literal["custom"]
    options: CodeFormulaVlmOptions


class ChartExtractionCustomPresetInfo(TypedDict):
    """Info for a custom chart extraction preset."""

    source: Literal["custom"]
    options: ChartExtractionVlmEngineOptions


class ChunkingCustomPresetInfo(TypedDict):
    """Info for a custom chunking preset."""

    source: Literal["custom"]
    options: Any


# Registry-specific types
VlmPresetInfo = Union[DoclingPresetInfo, VlmCustomPresetInfo]
PictureDescriptionPresetInfo = Union[
    DoclingPresetInfo, PictureDescriptionCustomPresetInfo
]
CodeFormulaPresetInfo = Union[DoclingPresetInfo, CodeFormulaCustomPresetInfo]
ChartExtractionPresetInfo = Union[DoclingPresetInfo, ChartExtractionCustomPresetInfo]


class LayoutCustomPresetInfo(TypedDict):
    """Info for a custom layout preset."""

    source: Literal["custom"]
    options: dict[str, Any]


class PictureClassificationCustomPresetInfo(TypedDict):
    """Info for a custom picture classification preset."""

    source: Literal["custom"]
    options: dict[str, Any]


class OcrCustomPresetInfo(TypedDict):
    """Info for a custom OCR preset."""

    source: Literal["custom"]
    options: dict[str, Any]


class TableStructureCustomPresetInfo(TypedDict):
    """Info for a custom table structure preset."""

    source: Literal["custom"]
    options: dict[str, Any]


# Registry-specific types
LayoutPresetInfo = Union[DoclingPresetInfo, LayoutCustomPresetInfo]
PictureClassificationPresetInfo = Union[
    DoclingPresetInfo, PictureClassificationCustomPresetInfo
]
OcrPresetInfo = Union[DoclingPresetInfo, OcrCustomPresetInfo]
TableStructurePresetInfo = Union[DoclingPresetInfo, TableStructureCustomPresetInfo]

# Generic preset info type for shared functions
ChunkingPresetInfo = Union[DoclingPresetInfo, ChunkingCustomPresetInfo]


AnyPresetInfo = Union[
    VlmPresetInfo,
    PictureDescriptionPresetInfo,
    CodeFormulaPresetInfo,
    ChartExtractionPresetInfo,
    ChunkingPresetInfo,
    LayoutPresetInfo,
    PictureClassificationPresetInfo,
    OcrPresetInfo,
    TableStructurePresetInfo,
]


# Pipelines that DoclingConverterManager.get_pdf_pipeline_opts can dispatch.
SUPPORTED_PIPELINES: tuple[ProcessingPipeline, ...] = (
    ProcessingPipeline.STANDARD,
    ProcessingPipeline.VLM,
)


class DoclingConverterManagerConfig(BaseModel):
    artifacts_path: Optional[Path] = None
    options_cache_size: int = 2
    enable_remote_services: bool = False
    allow_external_plugins: bool = False

    max_num_pages: int = sys.maxsize
    max_file_size: int = sys.maxsize

    # Pipeline Control
    default_pipeline: ProcessingPipeline = Field(
        default=ProcessingPipeline.STANDARD,
        description="Pipeline to use when a request does not specify one.",
    )
    allowed_pipelines: Optional[list[ProcessingPipeline]] = Field(
        default=None,
        description=(
            "List of pipelines a request may use. None means all supported "
            "pipelines are allowed. Must include default_pipeline."
        ),
    )

    # === Media (video) transcription control ===
    # Enforced server-side: the convert API has no media/ASR fields, so requests
    # can neither see nor override these. Transcription backend: video_asr_api_url
    # (remote OpenAI-compatible /audio/transcriptions endpoint, takes precedence)
    # or video_asr_preset (inline preset from docling.datamodel.asr_model_specs).
    video_enable_diarization: bool = Field(
        default=False,
        description="Force speaker diarization on the video pipeline.",
    )
    video_speaker_labels: bool = Field(
        default=True,
        description=(
            "Prefix video transcript text with the speaker label assigned by "
            "diarization, so the labels reach markdown/RAG consumers."
        ),
    )
    video_asr_api_url: Optional[str] = Field(
        default=None,
        description=(
            "OpenAI-compatible /audio/transcriptions endpoint used to transcribe "
            "video audio. When set it overrides video_asr_preset."
        ),
    )
    video_asr_api_key: Optional[str] = Field(
        default=None,
        description="Bearer token sent to video_asr_api_url.",
    )
    video_asr_api_model: Optional[str] = Field(
        default=None,
        description=(
            "Value of the `model` form field for video_asr_api_url, for servers "
            "that serve several models. Omitted when empty."
        ),
    )
    video_asr_api_compress: bool = Field(
        default=True,
        description=(
            "Transcode the extracted audio to Opus/OGG (~14 MB/h vs ~115 MB/h "
            "for 16 kHz mono WAV) before POSTing it to video_asr_api_url, so "
            "large meeting recordings fit typical gateway request-size limits. "
            "Falls back to the raw WAV if the server rejects the compressed "
            "upload."
        ),
    )
    video_generate_frame_images: bool = Field(
        default=True,
        description=(
            "Sample representative video frames and embed them as pictures. "
            "Disable for text-only consumers (e.g. RAG ingestion): skipping "
            "frame sampling removes a full ffmpeg decode of the video from "
            "the conversion."
        ),
    )
    video_frame_sampling_mode: str = Field(
        default="fixed_interval",
        description="Frame sampling strategy when video_generate_frame_images is on: fixed_interval or scene_change.",
    )
    video_max_sampled_frames: int = Field(
        default=200,
        description="Maximum number of frames sampled per video when video_generate_frame_images is on.",
    )
    video_picture_description_enabled: bool = Field(
        default=False,
        description=(
            "Run picture description (a VLM) over the sampled video frames and "
            "attach the descriptions to the document, so what was shown on "
            "screen becomes searchable text. Requires frames to be sampled "
            "(video_generate_frame_images=true)."
        ),
    )
    video_picture_description_preset: str = Field(
        default="smolvlm",
        description=(
            "Inline VLM preset for video picture description when "
            "video_picture_description_api_url is not set (docling preset id, "
            "e.g. smolvlm)."
        ),
    )
    video_picture_description_api_url: Optional[str] = Field(
        default=None,
        description=(
            "OpenAI-compatible chat-completions endpoint used to describe video "
            "frames. When set it overrides video_picture_description_preset."
        ),
    )
    video_picture_description_api_key: Optional[str] = Field(
        default=None,
        description="Bearer token sent to video_picture_description_api_url.",
    )
    video_picture_description_api_model: Optional[str] = Field(
        default=None,
        description=(
            "Model name sent in the request body to video_picture_description_api_url."
        ),
    )
    video_picture_description_prompt: Optional[str] = Field(
        default=None,
        description=(
            "Prompt for frame description. Defaults to docling's generic prompt; "
            "a slide-focused prompt (e.g. 'Transcribe the visible slide title "
            "and bullet points.') often works better for meeting recordings."
        ),
    )
    video_picture_description_concurrency: int = Field(
        default=4,
        description="Concurrent frame-description requests when using the API backend.",
    )
    video_timestamps: str = Field(
        default="none",
        description=(
            "Inline timestamps for media documents: 'inline' prefixes transcript "
            "texts and frame descriptions with [mm:ss]/[h:mm:ss] times from the "
            "TrackSource provenance, so RAG consumers can ask about moments in "
            "the recording. 'none' disables stamping."
        ),
    )
    video_cuts_per_minute: Optional[float] = Field(
        default=None,
        description=(
            "Target scene cuts per minute when video_frame_sampling_mode is "
            "scene_change. None = docling auto-calibrates."
        ),
    )
    video_asr_preset: str = Field(
        default="whisper_turbo",
        description=(
            "Inline ASR preset (name of an attribute of "
            "docling.datamodel.asr_model_specs, e.g. whisper_turbo, whisper_large) "
            "used when video_asr_api_url is not set."
        ),
    )

    # Threading pipeline
    queue_max_size: Optional[int] = None
    ocr_batch_size: Optional[int] = None
    layout_batch_size: Optional[int] = None
    table_batch_size: Optional[int] = None
    batch_polling_interval_seconds: Optional[float] = None

    # === NEW: Preset and Engine Control ===

    # VLM Pipeline Control
    default_vlm_preset: str = Field(
        default="granite_docling",
        description='Default VLM preset to use when user specifies "default".',
    )
    allowed_vlm_presets: Optional[list[str]] = Field(
        default=None,
        description="List of allowed VLM preset IDs. None means all presets are allowed.",
    )
    custom_vlm_presets: dict[str, Any] = Field(
        default_factory=dict,
        description="Custom VLM presets defined by admin. Maps preset ID to VlmConvertOptions.",
    )
    allowed_vlm_engines: Optional[list[str]] = Field(
        default=None,
        description="List of allowed VLM engine types. None means all engines are allowed.",
    )
    allow_custom_vlm_config: bool = Field(
        default=False,
        description="Whether users can specify custom VLM engine configurations.",
    )

    # Picture Description Control
    default_picture_description_preset: str = Field(
        default="smolvlm",
        description='Default picture description preset to use when user specifies "default".',
    )
    allowed_picture_description_presets: Optional[list[str]] = Field(
        default=None,
        description="List of allowed picture description preset IDs. None means all are allowed.",
    )
    custom_picture_description_presets: dict[str, Any] = Field(
        default_factory=dict,
        description="Custom picture description presets. Maps preset ID to PictureDescriptionVlmOptions.",
    )
    allowed_picture_description_engines: Optional[list[str]] = Field(
        default=None,
        description="List of allowed picture description engine types. None means all are allowed.",
    )
    allow_custom_picture_description_config: bool = Field(
        default=False,
        description="Whether users can specify custom picture description configurations.",
    )

    # Code/Formula Control
    default_code_formula_preset: str = Field(
        default="granite_docling",
        description='Default code/formula preset to use when user specifies "default".',
    )
    allowed_code_formula_presets: Optional[list[str]] = Field(
        default=None,
        description="List of allowed code/formula preset IDs. None means all are allowed.",
    )
    custom_code_formula_presets: dict[str, Any] = Field(
        default_factory=dict,
        description="Custom code/formula presets. Maps preset ID to CodeFormulaVlmOptions.",
    )
    allowed_code_formula_engines: Optional[list[str]] = Field(
        default=None,
        description="List of allowed code/formula engine types. None means all are allowed.",
    )
    allow_custom_code_formula_config: bool = Field(
        default=False,
        description="Whether users can specify custom code/formula configurations.",
    )

    # Chart Extraction Control
    default_chart_extraction_preset: str = Field(
        default="granite_vision_v4",
        description='Default chart extraction preset to use when user specifies "default".',
    )
    allowed_chart_extraction_presets: Optional[list[str]] = Field(
        default=None,
        description="List of allowed chart extraction preset IDs. None means all are allowed.",
    )
    custom_chart_extraction_presets: dict[str, Any] = Field(
        default_factory=dict,
        description="Custom chart extraction presets. Maps preset ID to ChartExtractionVlmEngineOptions.",
    )
    allowed_chart_extraction_engines: Optional[list[str]] = Field(
        default=None,
        description="List of allowed chart extraction engine types. None means all are allowed.",
    )
    allow_custom_chart_extraction_config: bool = Field(
        default=False,
        description="Whether users can specify custom chart extraction configurations.",
    )

    # === NEW: Kind Selection Control ===

    # Table Structure Control
    default_table_structure_kind: str = Field(
        default="docling_tableformer",
        description=(
            "Default table structure kind used when user doesn't provide custom config. "
            "This kind will use preset/default configuration."
        ),
    )

    allowed_table_structure_kinds: Optional[list[str]] = Field(
        default=None,
        description=(
            "List of allowed table structure kinds (pre-filter before factory). "
            "If None, all kinds from factory are allowed. "
            "The default_table_structure_kind is always implicitly allowed. "
            "Use this to block specific plugin kinds for security or policy reasons. "
            "Users can provide custom configs for any allowed kind."
        ),
        examples=[["docling_tableformer", "approved_plugin_kind"]],
    )

    # Table Structure Preset Control
    default_table_structure_preset: str = Field(
        default="tableformer_v1_accurate",
        description='Default table structure preset to use when user specifies "default".',
    )
    allowed_table_structure_presets: Optional[list[str]] = Field(
        default=None,
        description="List of allowed table structure preset IDs. None means all are allowed.",
    )
    custom_table_structure_presets: dict[str, Any] = Field(
        default_factory=dict,
        description="Custom table structure presets. Maps preset ID to table structure options dict with 'kind' field.",
    )
    allow_custom_table_structure_config: bool = Field(
        default=False,
        description="Whether users can specify custom table structure configurations.",
    )

    # Layout Control
    default_layout_kind: str = Field(
        default="docling_layout_default",
        description=(
            "Default layout kind used when user doesn't provide custom config. "
            "This kind will use preset/default configuration."
        ),
    )

    allowed_layout_kinds: Optional[list[str]] = Field(
        default=None,
        description=(
            "List of allowed layout kinds (pre-filter before factory). "
            "If None, all kinds from factory are allowed. "
            "The default_layout_kind is always implicitly allowed. "
            "Use this to block specific plugin kinds for security or policy reasons. "
            "Users can provide custom configs for any allowed kind."
        ),
        examples=[
            [
                "docling_layout_default",
                "layout_object_detection",
                "approved_plugin_kind",
            ]
        ],
    )

    default_layout_preset: str = Field(
        default="docling_layout_default",
        description='Default layout preset to use when user specifies "default".',
    )
    allowed_layout_presets: Optional[list[str]] = Field(
        default=None,
        description="List of allowed layout preset IDs. None means all are allowed.",
    )
    custom_layout_presets: dict[str, Any] = Field(
        default_factory=dict,
        description="Custom layout presets. Maps preset ID to layout options dict with 'kind' field.",
    )
    allow_custom_layout_config: bool = Field(
        default=False,
        description="Whether users can specify custom layout configurations.",
    )

    # Picture Classification Control
    default_picture_classification_preset: str = Field(
        default="document_figure_classifier_v2",
        description='Default picture classification preset to use when user specifies "default".',
    )
    allowed_picture_classification_presets: Optional[list[str]] = Field(
        default=None,
        description="List of allowed picture classification preset IDs. None means all are allowed.",
    )
    custom_picture_classification_presets: dict[str, Any] = Field(
        default_factory=dict,
        description="Custom picture classification presets. Maps preset ID to PictureClassificationOptions.",
    )
    allow_custom_picture_classification_config: bool = Field(
        default=False,
        description="Whether users can specify custom picture classification configurations.",
    )

    # OCR Control
    default_ocr_preset: str = Field(
        default="auto",
        description='Default OCR preset to use when user specifies "default".',
    )
    default_ocr_kind: str = Field(
        default="auto",
        description=(
            "Default OCR kind used when user doesn't provide custom config. "
            "This kind will use preset/default configuration."
        ),
    )
    allowed_ocr_presets: Optional[list[str]] = Field(
        default=None,
        description="List of allowed OCR preset IDs. None means all are allowed.",
    )
    custom_ocr_presets: dict[str, Any] = Field(
        default_factory=dict,
        description="Custom OCR presets. Maps preset ID to OCR options.",
    )

    default_chunking_preset: str = Field(
        default=DEFAULT_CHUNKING_PRESET,
        description='Default chunking preset to use when user specifies "default".',
    )
    allowed_chunking_presets: Optional[list[str]] = Field(
        default=None,
        description="List of allowed chunking preset IDs. None means all are allowed.",
    )
    custom_chunking_presets: dict[str, Any] = Field(
        default_factory=dict,
        description="Custom chunking presets. Maps preset ID to chunking options.",
    )
    allowed_ocr_kinds: Optional[list[str]] = Field(
        default=None,
        description="List of allowed OCR kinds. None means all are allowed.",
    )
    allow_custom_ocr_config: bool = Field(
        default=False,
        description="Whether users can specify custom OCR configurations.",
    )

    @model_validator(mode="after")
    def validate_pipelines(self) -> "DoclingConverterManagerConfig":
        configured = [self.default_pipeline, *(self.allowed_pipelines or [])]
        unsupported = sorted(
            {p.value for p in configured if p not in SUPPORTED_PIPELINES}
        )
        if unsupported:
            raise ValueError(
                f"Pipelines {unsupported} are not supported. "
                f"Supported pipelines: {[p.value for p in SUPPORTED_PIPELINES]}."
            )
        # Requests that omit the pipeline get the default, so it must be allowed.
        if (
            self.allowed_pipelines is not None
            and self.default_pipeline not in self.allowed_pipelines
        ):
            raise ValueError(
                f"default_pipeline '{self.default_pipeline.value}' is not in "
                f"allowed_pipelines {[p.value for p in self.allowed_pipelines]}."
            )
        return self


# Custom serializer for PdfFormatOption
# (model_dump_json does not work with some classes)
def _hash_pdf_format_option(pdf_format_option: PdfFormatOption) -> bytes:
    data = pdf_format_option.model_dump(serialize_as_any=True)

    # pipeline_options are not fully serialized by model_dump, dedicated pass
    if pdf_format_option.pipeline_options:
        data["pipeline_options"] = pdf_format_option.pipeline_options.model_dump(
            serialize_as_any=True, mode="json"
        )
        data["pipeline_options_type"] = (
            f"{pdf_format_option.pipeline_options.__class__.__module__}."
            f"{pdf_format_option.pipeline_options.__class__.__qualname__}"
        )
    else:
        data["pipeline_options_type"] = None

    # Replace `pipeline_cls` with a string representation
    pipeline_cls = pdf_format_option.pipeline_cls
    data["pipeline_cls"] = (
        f"{pipeline_cls.__module__}.{pipeline_cls.__qualname__}"
        if pipeline_cls is not None
        else "None"
    )

    # Replace `backend` with a string representation
    backend = pdf_format_option.backend
    data["backend"] = (
        f"{backend.__module__}.{backend.__qualname__}"
        if backend is not None
        else "None"
    )

    # Serialize the dictionary to JSON with sorted keys to have consistent hashes
    serialized_data = json.dumps(data, sort_keys=True)
    options_hash = hashlib.sha1(
        serialized_data.encode(), usedforsecurity=False
    ).digest()
    return options_hash


def _to_list_of_strings(input_value: Union[str, list[str]]) -> list[str]:
    def split_and_strip(value: str) -> list[str]:
        if re.search(r"[;,]", value):
            return [item.strip() for item in re.split(r"[;,]", value)]
        else:
            return [value.strip()]

    if isinstance(input_value, str):
        return split_and_strip(input_value)
    elif isinstance(input_value, list):
        result = []
        for item in input_value:
            result.extend(split_and_strip(str(item)))
        return result
    else:
        raise ValueError("Invalid input: must be a string or a list of strings.")


def _install_video_speaker_labels() -> None:
    """Inline diarization speaker labels into the video transcript text.

    Upstream attaches the speaker to ``TrackSource.voice`` only; neither the
    markdown serializer (docling-core) nor Open WebUI's ``md_content``-based RAG
    ingestion render it, so the labels would be computed and thrown away.
    Wrapping ``docling.pipeline.video_pipeline.assign_speakers`` prefixes each
    transcript item with ``[SPEAKER_NN] `` in every output format. No-op when
    diarization is off (transcript items carry no speaker). Idempotent.
    """
    import docling.pipeline.video_pipeline as video_pipeline_module
    from docling.utils.speaker_diarization import assign_speakers

    if getattr(video_pipeline_module.assign_speakers, "_bf_speaker_labels", False):
        return

    def _assign_speakers_with_labels(transcript_items, diarization):
        items = assign_speakers(transcript_items, diarization)
        for item in items:
            speaker = getattr(item, "speaker", None)
            if speaker and item.text and not item.text.startswith(f"[{speaker}]"):
                item.text = f"[{speaker}] {item.text}"
        return items

    _assign_speakers_with_labels._bf_speaker_labels = True  # type: ignore[attr-defined]
    video_pipeline_module.assign_speakers = _assign_speakers_with_labels


def _install_api_asr_compression() -> None:
    """Transcode audio to Opus/OGG before POSTing it to the remote ASR API.

    The video pipeline extracts a 16 kHz mono PCM WAV (~115 MB per hour of
    recording) and ``_ApiAsrModel`` posts it verbatim — meeting recordings
    blow past typical gateway request-size limits (observed: a 64 MiB cap
    rejecting a ~117 MB / ~1 h WAV). Wrapping ``_ApiAsrModel.transcribe``
    transcodes to Opus/OGG (32 kbps mono, ~14 MB/h) with ffmpeg and posts
    that instead, falling back to the raw WAV when the server rejects the
    compressed upload (or when transcoding produces no gain). Idempotent.
    """
    import subprocess
    from pathlib import Path

    from docling.pipeline.asr_transcriber import _ApiAsrModel

    if getattr(_ApiAsrModel.transcribe, "_bf_opus", False):
        return

    _transcribe_orig = _ApiAsrModel.transcribe

    def _transcode_to_opus(wav_path: Path) -> Path | None:
        out_path = wav_path.with_suffix(".ogg")
        try:
            proc = subprocess.run(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-i",
                    str(wav_path),
                    "-vn",
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    "-c:a",
                    "libopus",
                    "-b:a",
                    "32k",
                    str(out_path),
                ],
                capture_output=True,
                timeout=900,
            )
        except Exception as exc:
            _log.warning("Opus transcode failed (%s); posting the WAV as-is.", exc)
            return None
        if (
            proc.returncode != 0
            or not out_path.exists()
            or out_path.stat().st_size == 0
        ):
            _log.warning(
                "Opus transcode failed (rc=%s): %s; posting the WAV as-is.",
                proc.returncode,
                (proc.stderr or b"")[-300:],
            )
            return None
        if out_path.stat().st_size >= wav_path.stat().st_size:
            # No gain (e.g. already-compressed input): post the original.
            out_path.unlink(missing_ok=True)
            return None
        _log.info(
            "Transcoded audio for remote ASR: %s (%d bytes) -> %s (%d bytes)",
            wav_path.name,
            wav_path.stat().st_size,
            out_path.name,
            out_path.stat().st_size,
        )
        return out_path

    def _transcribe_with_compression(self, fpath):
        compressed: Path | None = None
        try:
            compressed = _transcode_to_opus(fpath)
        except Exception as exc:  # never fail the conversion over compression
            _log.warning("Opus transcode failed (%s); posting the WAV as-is.", exc)
        if compressed is None:
            return _transcribe_orig(self, fpath)
        try:
            return _transcribe_orig(self, compressed)
        except Exception as exc:
            _log.warning(
                "Remote ASR rejected the compressed audio (%s); "
                "retrying with the original WAV.",
                exc,
            )
            return _transcribe_orig(self, fpath)
        finally:
            compressed.unlink(missing_ok=True)

    _transcribe_with_compression._bf_opus = True  # type: ignore[attr-defined]
    _ApiAsrModel.transcribe = _transcribe_with_compression


def _install_video_picture_description(
    picture_description_options: Any,
    enable_remote_services: bool,
    allow_external_plugins: bool,
) -> None:
    """Make VideoPipeline run picture description over the sampled frames.

    Upstream only wires enrichment models (picture description,
    classification, chart extraction) into the PDF/simple pipelines;
    VideoPipeline inherits an empty ``enrichment_pipe`` and never populates
    it, so ``do_picture_description`` would silently do nothing for video
    inputs. Wrapping ``VideoPipeline.__init__`` appends the picture
    description model after the pipeline is constructed; the generic
    ``BasePipeline.execute`` enrichment stage then runs it over every
    sampled frame. Descriptions are stored in ``PictureMeta.description``,
    which the markdown serializer renders next to the frame — i.e. inline
    in the transcript track at the right timestamp. Idempotent.
    """
    import docling.pipeline.video_pipeline as video_pipeline_module
    from docling.models.factories import get_picture_description_factory

    if getattr(
        video_pipeline_module.VideoPipeline.__init__,
        "_bf_picture_description",
        False,
    ):
        return

    orig_init = video_pipeline_module.VideoPipeline.__init__

    def _init_with_picture_description(self, pipeline_options):
        orig_init(self, pipeline_options)
        factory = get_picture_description_factory(
            allow_external_plugins=allow_external_plugins
        )
        model = factory.create_instance(
            options=picture_description_options,
            enabled=True,
            enable_remote_services=enable_remote_services,
            artifacts_path=self.artifacts_path,
            accelerator_options=pipeline_options.accelerator_options,
        )
        self.enrichment_pipe.append(model)

    _init_with_picture_description._bf_picture_description = True  # type: ignore[attr-defined]
    video_pipeline_module.VideoPipeline.__init__ = _init_with_picture_description


class DoclingConverterManager:
    def __init__(self, config: DoclingConverterManagerConfig):
        self.config = config

        # Fail fast on a misconfigured video ASR preset (instead of failing on
        # the first video conversion), and install the speaker-label wrapper.
        if not config.video_asr_api_url:
            preset_name = config.video_asr_preset.strip().upper()
            if not hasattr(asr_model_specs, preset_name):
                raise ValueError(
                    f"Unknown video_asr_preset '{config.video_asr_preset}': must be "
                    "an attribute of docling.datamodel.asr_model_specs "
                    "(e.g. WHISPER_TURBO, WHISPER_LARGE)."
                )
        if config.video_speaker_labels:
            _install_video_speaker_labels()
        if config.video_asr_api_url and config.video_asr_api_compress:
            _install_api_asr_compression()
        if config.video_picture_description_enabled:
            if config.video_picture_description_api_url:
                pd_options: Any = PictureDescriptionApiOptions(
                    url=config.video_picture_description_api_url,
                    headers=(
                        {
                            "Authorization": (
                                f"Bearer {config.video_picture_description_api_key}"
                            )
                        }
                        if config.video_picture_description_api_key
                        else {}
                    ),
                    params=(
                        {"model": config.video_picture_description_api_model}
                        if config.video_picture_description_api_model
                        else {}
                    ),
                    prompt=(
                        config.video_picture_description_prompt
                        or "Describe this image in a few sentences."
                    ),
                    timeout=120.0,
                    concurrency=config.video_picture_description_concurrency,
                )
                pd_remote = True
            else:
                pd_options = PictureDescriptionVlmEngineOptions.from_preset(
                    config.video_picture_description_preset
                )
                pd_remote = False
            _install_video_picture_description(
                pd_options,
                enable_remote_services=pd_remote,
                allow_external_plugins=config.allow_external_plugins,
            )

        self.ocr_factory = get_ocr_factory(
            allow_external_plugins=self.config.allow_external_plugins
        )

        # Initialize factories for kind selection
        self.table_structure_factory = get_table_structure_factory(
            allow_external_plugins=self.config.allow_external_plugins
        )

        self.layout_factory = get_layout_factory(
            allow_external_plugins=self.config.allow_external_plugins
        )

        self._options_map: dict[bytes, PdfFormatOption] = {}
        self._get_converter_from_hash = self._create_converter_cache_from_hash(
            cache_size=self.config.options_cache_size
        )

        self._cache_lock = threading.Lock()

        # Build preset registries
        self._build_preset_registries()

        # Build kind registries
        self._build_kind_registries()

    def apply_inline_timestamps(self, document: Any) -> None:
        """Prefix media transcript/description text with [mm:ss] times.

        Only acts when video_timestamps == "inline"; a no-op otherwise (and a
        no-op for documents without TrackSource provenance, i.e. non-media
        documents). Called by the RQ worker on each converted document before
        the result is exported and stored.
        """
        if self.config.video_timestamps != "inline" or document is None:
            return
        stamped = _inject_inline_timestamps(document)
        if stamped:
            _log.info("Stamped %d item(s) with inline timestamps", stamped)

    def _create_converter_cache_from_hash(
        self, cache_size: int
    ) -> Callable[[bytes], DocumentConverter]:
        @lru_cache(maxsize=cache_size)
        def _get_converter_from_hash(options_hash: bytes) -> DocumentConverter:
            pdf_format_option = self._options_map[options_hash]
            image_format_option: FormatOption = pdf_format_option
            if isinstance(pdf_format_option.pipeline_cls, type) and issubclass(
                pdf_format_option.pipeline_cls, VlmPipeline
            ):
                image_format_option = ImageFormatOption(
                    pipeline_cls=pdf_format_option.pipeline_cls,
                    pipeline_options=pdf_format_option.pipeline_options,
                    backend_options=pdf_format_option.backend_options,
                )

            format_options: dict[InputFormat, FormatOption] = {
                InputFormat.PDF: pdf_format_option,
                InputFormat.IMAGE: image_format_option,
            }

            # Propagate picture description/classification/chart-extraction
            # options to SimplePipeline-based office formats too. Without this,
            # do_picture_description and friends are silently ignored for
            # DOCX/PPTX/XLSX/HTML/ODT/ODS/ODP/EPUB, even though SimplePipeline runs
            # the same enrichment stage as the PDF pipeline.
            office_pipeline_options = pdf_format_option.pipeline_options
            include_images = office_pipeline_options.generate_picture_images
            format_options[InputFormat.DOCX] = WordFormatOption(
                pipeline_options=office_pipeline_options
            )
            format_options[InputFormat.PPTX] = PowerpointFormatOption(
                pipeline_options=office_pipeline_options
            )
            format_options[InputFormat.XLSX] = ExcelFormatOption(
                pipeline_options=office_pipeline_options
            )
            # Remote and local fetching are off, so only inline data: images are read.
            format_options[InputFormat.HTML] = HTMLFormatOption(
                pipeline_options=office_pipeline_options,
                backend_options=HTMLBackendOptions(fetch_images=include_images),
            )
            format_options[InputFormat.ODT] = OdtFormatOption(
                pipeline_options=office_pipeline_options
            )
            format_options[InputFormat.ODS] = OdsFormatOption(
                pipeline_options=office_pipeline_options
            )
            format_options[InputFormat.ODP] = OdpFormatOption(
                pipeline_options=office_pipeline_options
            )
            # The EPUB backend reads the images packed in the archive only
            # with fetch_images and enable_local_fetch, confined to the
            # directory it extracts the archive into.
            format_options[InputFormat.EPUB] = EpubFormatOption(
                pipeline_options=office_pipeline_options,
                backend_options=EpubBackendOptions(
                    fetch_images=include_images,
                    enable_local_fetch=include_images,
                ),
            )

            # Media (video) transcription options — enforced server-side. The
            # convert API has no media/ASR fields, so requests can neither see
            # nor override these; everything comes from
            # DoclingConverterManagerConfig (docling-serve settings / env).
            if self.config.video_asr_api_url:
                # Remote OpenAI-compatible transcription (e.g. a shared
                # Whisper-Large-V3 service). API-based ASR models are gated on
                # enable_remote_services; this endpoint is admin-configured via
                # settings, so allow it for the video pipeline even when the
                # serve-level flag (which guards client-requested remote
                # models) is off.
                video_asr_options: Any = ApiAsrOptions(
                    url=self.config.video_asr_api_url,
                    headers=(
                        {"Authorization": f"Bearer {self.config.video_asr_api_key}"}
                        if self.config.video_asr_api_key
                        else {}
                    ),
                    model=self.config.video_asr_api_model,
                    timeout=1800.0,  # long meetings on a busy server
                )
            else:
                video_asr_options = getattr(
                    asr_model_specs, self.config.video_asr_preset.strip().upper()
                )
            format_options[InputFormat.VIDEO] = VideoFormatOption(
                pipeline_options=VideoPipelineOptions(
                    enable_diarization=self.config.video_enable_diarization,
                    enable_remote_services=(
                        self.config.enable_remote_services
                        or bool(self.config.video_asr_api_url)
                    ),
                    asr_options=video_asr_options,
                    generate_frame_images=self.config.video_generate_frame_images,
                    frame_sampling_mode=VideoFrameSamplingMode(
                        self.config.video_frame_sampling_mode
                    ),
                    max_sampled_frames=self.config.video_max_sampled_frames,
                    cuts_per_minute=self.config.video_cuts_per_minute,
                ),
            )

            return DocumentConverter(format_options=format_options)

        return _get_converter_from_hash

    def clear_cache(self):
        self._get_converter_from_hash.cache_clear()

    def _build_preset_registries(self):  # noqa: C901
        """Build internal registries of allowed presets."""
        # VLM Pipeline Registry
        self.vlm_preset_registry: dict[str, VlmPresetInfo] = {}

        # ALWAYS add "default" preset (stable, guaranteed)
        if self.config.default_vlm_preset in self.config.custom_vlm_presets:
            self.vlm_preset_registry["default"] = {
                "source": "custom",
                "options": self.config.custom_vlm_presets[
                    self.config.default_vlm_preset
                ],
            }
        else:
            self.vlm_preset_registry["default"] = {
                "source": "docling",
                "preset_id": self.config.default_vlm_preset,
            }

        # Add Docling built-in presets (if allowed)
        if self.config.allowed_vlm_presets is None:
            # Allow all Docling presets
            for preset_id in VlmConvertOptions.list_preset_ids():
                if preset_id != "default":
                    self.vlm_preset_registry[preset_id] = {
                        "source": "docling",
                        "preset_id": preset_id,
                    }
        else:
            # Only allow specified presets
            for preset_id in self.config.allowed_vlm_presets:
                if preset_id != "default":
                    self.vlm_preset_registry[preset_id] = {
                        "source": "docling",
                        "preset_id": preset_id,
                    }

        # Add custom presets (always allowed)
        for preset_id, preset_options in self.config.custom_vlm_presets.items():
            self.vlm_preset_registry[preset_id] = {
                "source": "custom",
                "options": preset_options,
            }

        # Picture Description Registry
        self.picture_description_preset_registry: dict[
            str, PictureDescriptionPresetInfo
        ] = {}

        if (
            self.config.default_picture_description_preset
            in self.config.custom_picture_description_presets
        ):
            self.picture_description_preset_registry["default"] = {
                "source": "custom",
                "options": self.config.custom_picture_description_presets[
                    self.config.default_picture_description_preset
                ],
            }
        else:
            self.picture_description_preset_registry["default"] = {
                "source": "docling",
                "preset_id": self.config.default_picture_description_preset,
            }

        # Add Docling built-in presets (if allowed)
        if self.config.allowed_picture_description_presets is None:
            # Allow all Docling presets
            preset_ids = PictureDescriptionVlmEngineOptions.list_preset_ids()
        else:
            # Only allow specified presets
            preset_ids = self.config.allowed_picture_description_presets
        for preset_id in preset_ids:
            if preset_id != "default":
                self.picture_description_preset_registry[preset_id] = {
                    "source": "docling",
                    "preset_id": preset_id,
                }

        # Add custom presets
        for (
            preset_id,
            preset_options,
        ) in self.config.custom_picture_description_presets.items():
            self.picture_description_preset_registry[preset_id] = {
                "source": "custom",
                "options": preset_options,
            }

        # Code/Formula Registry
        self.code_formula_preset_registry: dict[str, CodeFormulaPresetInfo] = {}

        if (
            self.config.default_code_formula_preset
            in self.config.custom_code_formula_presets
        ):
            self.code_formula_preset_registry["default"] = {
                "source": "custom",
                "options": self.config.custom_code_formula_presets[
                    self.config.default_code_formula_preset
                ],
            }
        else:
            self.code_formula_preset_registry["default"] = {
                "source": "docling",
                "preset_id": self.config.default_code_formula_preset,
            }

        # Add Docling built-in presets (if allowed)
        if self.config.allowed_code_formula_presets is None:
            # Allow all Docling presets
            preset_ids = CodeFormulaVlmOptions.list_preset_ids()
        else:
            # Only allow specified presets
            preset_ids = self.config.allowed_code_formula_presets
        for preset_id in preset_ids:
            if preset_id != "default":
                self.code_formula_preset_registry[preset_id] = {
                    "source": "docling",
                    "preset_id": preset_id,
                }

        # Add custom presets
        for (
            preset_id,
            preset_options,
        ) in self.config.custom_code_formula_presets.items():
            self.code_formula_preset_registry[preset_id] = {
                "source": "custom",
                "options": preset_options,
            }

        # Chart Extraction Registry
        self.chart_extraction_preset_registry: dict[str, ChartExtractionPresetInfo] = {}

        if (
            self.config.default_chart_extraction_preset
            in self.config.custom_chart_extraction_presets
        ):
            self.chart_extraction_preset_registry["default"] = {
                "source": "custom",
                "options": self.config.custom_chart_extraction_presets[
                    self.config.default_chart_extraction_preset
                ],
            }
        else:
            self.chart_extraction_preset_registry["default"] = {
                "source": "docling",
                "preset_id": self.config.default_chart_extraction_preset,
            }

        # Add Docling built-in presets (if allowed)
        if self.config.allowed_chart_extraction_presets is None:
            # Allow all Docling presets
            preset_ids = ChartExtractionVlmEngineOptions.list_preset_ids()
        else:
            preset_ids = self.config.allowed_chart_extraction_presets
        for preset_id in preset_ids:
            if preset_id != "default":
                self.chart_extraction_preset_registry[preset_id] = {
                    "source": "docling",
                    "preset_id": preset_id,
                }

        # Add custom presets
        for (
            preset_id,
            preset_options,
        ) in self.config.custom_chart_extraction_presets.items():
            self.chart_extraction_preset_registry[preset_id] = {
                "source": "custom",
                "options": preset_options,
            }

        # Layout Registry
        self.layout_preset_registry: dict[str, LayoutPresetInfo] = {}

        self.layout_preset_registry["default"] = {
            "source": "docling",
            "preset_id": self.config.default_layout_preset,
        }

        # Add allowed presets if specified
        if self.config.allowed_layout_presets is not None:
            for preset_id in self.config.allowed_layout_presets:
                if preset_id != "default":
                    self.layout_preset_registry[preset_id] = {
                        "source": "docling",
                        "preset_id": preset_id,
                    }

        # Add custom presets
        for preset_id, preset_options in self.config.custom_layout_presets.items():
            self.layout_preset_registry[preset_id] = {
                "source": "custom",
                "options": preset_options,
            }

        # Picture Classification Registry
        self.picture_classification_preset_registry: dict[
            str, PictureClassificationPresetInfo
        ] = {}

        self.picture_classification_preset_registry["default"] = {
            "source": "docling",
            "preset_id": self.config.default_picture_classification_preset,
        }

        # Add Docling built-in presets (if allowed)
        if self.config.allowed_picture_classification_presets is None:
            # Allow all Docling presets
            preset_ids = DocumentPictureClassifierOptions.list_preset_ids()
        else:
            # Only allow specified presets
            preset_ids = self.config.allowed_picture_classification_presets
        for preset_id in preset_ids:
            if preset_id != "default":
                self.picture_classification_preset_registry[preset_id] = {
                    "source": "docling",
                    "preset_id": preset_id,
                }

        # Add custom presets
        for (
            preset_id,
            preset_options,
        ) in self.config.custom_picture_classification_presets.items():
            self.picture_classification_preset_registry[preset_id] = {
                "source": "custom",
                "options": preset_options,
            }

        # OCR Registry
        self.ocr_preset_registry: dict[str, OcrPresetInfo] = {}

        self.ocr_preset_registry["default"] = {
            "source": "docling",
            "preset_id": self.config.default_ocr_preset,
        }

        # Register each factory kind as a preset
        available_ocr_kinds = self.ocr_factory.registered_kind
        for kind in available_ocr_kinds:
            self.ocr_preset_registry[kind] = {
                "source": "docling",
                "preset_id": kind,
            }

        # Add allowed presets if specified (filter the auto-registered ones)
        if self.config.allowed_ocr_presets is not None:
            # Remove presets not in allowed list
            allowed_set = set(self.config.allowed_ocr_presets)
            allowed_set.add("default")  # Always allow default
            self.ocr_preset_registry = {
                k: v for k, v in self.ocr_preset_registry.items() if k in allowed_set
            }

        # Add custom presets
        for preset_id, preset_options in self.config.custom_ocr_presets.items():
            self.ocr_preset_registry[preset_id] = {
                "source": "custom",
                "options": preset_options,
            }

        # Chunking Registry
        self.chunking_preset_registry: dict[str, ChunkingPresetInfo] = {}

        self.chunking_preset_registry["default"] = {
            "source": "docling",
            "preset_id": self.config.default_chunking_preset,
        }

        if self.config.allowed_chunking_presets is None:
            for preset_id in CHUNKING_PRESETS:
                self.chunking_preset_registry[preset_id] = {
                    "source": "docling",
                    "preset_id": preset_id,
                }
        else:
            for preset_id in self.config.allowed_chunking_presets:
                self.chunking_preset_registry[preset_id] = {
                    "source": "docling",
                    "preset_id": preset_id,
                }

        for preset_id, preset_options in self.config.custom_chunking_presets.items():
            self.chunking_preset_registry[preset_id] = {
                "source": "custom",
                "options": preset_options,
            }

        # Table Structure Registry
        self.table_structure_preset_registry: dict[str, TableStructurePresetInfo] = {}

        # Add built-in presets
        built_in_presets = {
            "tableformer_v1_accurate": {
                "kind": "docling_tableformer",
                "mode": "accurate",
            },
            "tableformer_v1_fast": {
                "kind": "docling_tableformer",
                "mode": "fast",
            },
            "tableformer_v2": {
                "kind": "docling_tableformer_v2",
            },
        }

        for preset_id, preset_options in built_in_presets.items():
            self.table_structure_preset_registry[preset_id] = {
                "source": "custom",
                "options": preset_options,
            }

        # Filter presets if allowed list is specified
        if self.config.allowed_table_structure_presets is not None:
            allowed_set = set(self.config.allowed_table_structure_presets)
            self.table_structure_preset_registry = {
                k: v
                for k, v in self.table_structure_preset_registry.items()
                if k in allowed_set
            }

        # Add custom presets from config (these override built-in presets)
        for (
            preset_id,
            preset_options,
        ) in self.config.custom_table_structure_presets.items():
            self.table_structure_preset_registry[preset_id] = {
                "source": "custom",
                "options": preset_options,
            }

    def _build_kind_registries(self):
        """Build registries of available kinds from factories."""
        # Table Structure Kinds
        self.available_table_structure_kinds = (
            self.table_structure_factory.registered_kind
        )

        # Layout Kinds
        self.available_layout_kinds = self.layout_factory.registered_kind

        # OCR Kinds
        self.available_ocr_kinds = self.ocr_factory.registered_kind

    def _validate_kind_available(
        self, kind: str, available_kinds: list[str], stage_name: str
    ) -> None:
        """Validate that a kind is available from the factory."""
        if kind not in available_kinds:
            raise ValueError(
                f"{stage_name} kind '{kind}' is not available. "
                f"Available kinds: {', '.join(available_kinds)}. "
                f"If this is a plugin, ensure it is properly installed."
            )

    def _validate_kind_allowed(
        self,
        kind: str,
        allowed_kinds: Optional[list[str]],
        default_kind: str,
        stage_name: str,
    ) -> None:
        """Validate that a kind is allowed by admin configuration (pre-filter)."""
        # Default kind is always allowed
        if kind == default_kind:
            return

        # If no allowlist, all kinds are allowed
        if allowed_kinds is None:
            return

        # Check if kind is in allowlist
        if kind not in allowed_kinds:
            raise ValueError(
                f"{stage_name} kind '{kind}' is not allowed by administrator. "
                f"Allowed kinds: {', '.join([default_kind, *allowed_kinds])}. "
                f"Contact your administrator to enable this kind."
            )

    def _resolve_pipeline(self, request: ConvertDocumentsOptions) -> ProcessingPipeline:
        """Return the request's pipeline, or the default, if it is allowed."""
        pipeline = (
            request.pipeline
            if request.pipeline is not None
            else self.config.default_pipeline
        )
        allowed = self.config.allowed_pipelines or list(SUPPORTED_PIPELINES)
        if pipeline not in allowed:
            raise ValueError(
                f"Pipeline '{pipeline.value}' is not allowed. "
                f"Allowed pipelines: {', '.join(p.value for p in allowed)}"
            )
        return pipeline

    def _validate_preset(
        self,
        preset_id: str,
        registry: Mapping[str, AnyPresetInfo],
        preset_type: str,
    ) -> None:
        """Generic preset validation."""
        if preset_id not in registry:
            allowed = list(registry.keys())
            raise ValueError(
                f"{preset_type} preset '{preset_id}' is not allowed. "
                f"Allowed presets: {', '.join(allowed)}"
            )

    def _validate_custom_config_allowed(self, config_type: str) -> None:
        """Validate that custom configuration is allowed."""
        if config_type == "vlm" and not self.config.allow_custom_vlm_config:
            raise ValueError(
                "Custom VLM configuration is not allowed. "
                "Please use a preset or contact your administrator."
            )
        elif (
            config_type == "picture_description"
            and not self.config.allow_custom_picture_description_config
        ):
            raise ValueError(
                "Custom picture description configuration is not allowed. "
                "Please use a preset or contact your administrator."
            )
        elif (
            config_type == "code_formula"
            and not self.config.allow_custom_code_formula_config
        ):
            raise ValueError(
                "Custom code/formula configuration is not allowed. "
                "Please use a preset or contact your administrator."
            )
        elif (
            config_type == "table_structure"
            and not self.config.allow_custom_table_structure_config
        ):
            raise ValueError(
                "Custom table structure configuration is not allowed. "
                "Please use a preset or contact your administrator."
            )
        elif config_type == "layout" and not self.config.allow_custom_layout_config:
            raise ValueError(
                "Custom layout configuration is not allowed. "
                "Please use a preset or contact your administrator."
            )
        elif (
            config_type == "picture_classification"
            and not self.config.allow_custom_picture_classification_config
        ):
            raise ValueError(
                "Custom picture classification configuration is not allowed. "
                "Please use a preset or contact your administrator."
            )
        elif config_type == "ocr" and not self.config.allow_custom_ocr_config:
            raise ValueError(
                "Custom OCR configuration is not allowed. "
                "Please use a preset or contact your administrator."
            )
        elif (
            config_type == "chart_extraction"
            and not self.config.allow_custom_chart_extraction_config
        ):
            raise ValueError(
                "Custom chart extraction configuration is not allowed. "
                "Please use a preset or contact your administrator."
            )

    def _validate_engine_allowed(
        self, engine_type: str, allowed_engines: Optional[list[str]]
    ) -> None:
        """Validate that engine type is allowed."""
        if allowed_engines is not None and engine_type not in allowed_engines:
            raise ValueError(
                f"Engine '{engine_type}' is not allowed. "
                f"Allowed engines: {', '.join(allowed_engines)}"
            )

    def _instantiate_custom_preset_options(
        self, config_dict: dict, options_model: Type[BaseModel]
    ) -> BaseModel:
        """Validate a raw custom-preset dict into its options model.

        Custom presets come from admin config (e.g. env vars) as plain dicts, so
        they need the same engine_options instantiation and model validation
        that the custom_config request path already applies.
        """
        config_dict = config_dict.copy()
        if "engine_options" in config_dict and isinstance(
            config_dict["engine_options"], dict
        ):
            config_dict["engine_options"] = self._instantiate_engine_options(
                config_dict["engine_options"]
            )
        return options_model.model_validate(config_dict)

    def _get_options_from_preset(
        self,
        preset_id: str,
        registry: Mapping[str, AnyPresetInfo],
        preset_type: str,
        allowed_engines: Optional[list[str]],
        from_preset_func: Optional[Callable[[str], Any]] = None,
        custom_options_model: Optional[Type[BaseModel]] = None,
    ) -> Any:
        """Generic method to get options from preset with engine validation.

        Args:
            preset_id: The preset identifier
            registry: The preset registry to look up
            preset_type: Human-readable type name for error messages
            allowed_engines: List of allowed engine types (None means all allowed)
            from_preset_func: Optional function to create options from preset_id (e.g., VlmConvertOptions.from_preset)
            custom_options_model: Options model used to validate a custom preset that is
                still a raw dict (e.g. PictureDescriptionVlmEngineOptions)

        Returns:
            Options object or preset_id string (for legacy handling)
        """
        # Validate preset is allowed
        self._validate_preset(preset_id, registry, preset_type)

        preset_info = registry[preset_id]

        if preset_info["source"] == "docling":
            # Use Docling built-in preset
            if from_preset_func is not None:
                options = from_preset_func(preset_info["preset_id"])

                # Validate engine is allowed
                if allowed_engines is not None and hasattr(options, "engine_options"):
                    engine_type = options.engine_options.engine_type
                    self._validate_engine_allowed(engine_type, allowed_engines)

                return options
            else:
                # Return preset_id for legacy handling
                # TODO: Update when all options have from_preset method
                return preset_info["preset_id"]
        else:  # custom preset
            # Use admin-configured preset
            preset_options: Any = preset_info["options"]

            if isinstance(preset_options, dict) and custom_options_model is not None:
                preset_options = self._instantiate_custom_preset_options(
                    preset_options, custom_options_model
                )

            # Validate engine is allowed (only for options that have engine_options)
            if allowed_engines is not None and hasattr(
                preset_options, "engine_options"
            ):
                engine_type = preset_options.engine_options.engine_type
                self._validate_engine_allowed(engine_type, allowed_engines)

            return preset_options

    def _instantiate_engine_options(
        self, engine_options_dict: dict
    ) -> BaseVlmEngineOptions:
        """Instantiate the correct engine options class based on engine_type.

        Pydantic doesn't automatically discriminate BaseVlmEngineOptions subclasses,
        so we need to manually instantiate the correct class based on engine_type.
        """
        engine_type = engine_options_dict.get("engine_type")

        if not engine_type:
            raise ValueError("engine_options must contain 'engine_type' field")

        # Map engine_type to the correct class
        engine_class_map: dict[VlmEngineType, Type[BaseVlmEngineOptions]] = {
            VlmEngineType.MLX: MlxVlmEngineOptions,
            VlmEngineType.TRANSFORMERS: TransformersVlmEngineOptions,
            VlmEngineType.VLLM: VllmVlmEngineOptions,
            VlmEngineType.API: ApiVlmEngineOptions,
            VlmEngineType.API_OLLAMA: ApiVlmEngineOptions,
            VlmEngineType.API_LMSTUDIO: ApiVlmEngineOptions,
            VlmEngineType.API_OPENAI: ApiVlmEngineOptions,
            VlmEngineType.AUTO_INLINE: AutoInlineVlmEngineOptions,
        }

        # Handle string engine_type (convert to enum if needed)
        if isinstance(engine_type, str):
            try:
                engine_type = VlmEngineType(engine_type)
            except ValueError:
                raise ValueError(f"Invalid engine_type: {engine_type}")

        engine_class = engine_class_map.get(engine_type)
        if not engine_class:
            raise ValueError(f"Unsupported engine_type: {engine_type}")

        return engine_class.model_validate(engine_options_dict)

    def _parse_vlm_options(
        self, request: ConvertDocumentsOptions
    ) -> Optional[VlmConvertOptions]:
        """Parse VLM options from preset OR custom config."""
        # Option 1: Preset (recommended)
        if request.vlm_pipeline_preset:
            return self._get_options_from_preset(
                request.vlm_pipeline_preset,
                self.vlm_preset_registry,
                "VLM",
                self.config.allowed_vlm_engines,
                VlmConvertOptions.from_preset,
                VlmConvertOptions,
            )

        # Option 2: Custom config (if allowed)
        if request.vlm_pipeline_custom_config:
            self._validate_custom_config_allowed("vlm")

            # If it's already a VlmConvertOptions object, validate and return
            if isinstance(request.vlm_pipeline_custom_config, VlmConvertOptions):
                # Validate engine is allowed
                if self.config.allowed_vlm_engines is not None:
                    engine_type = (
                        request.vlm_pipeline_custom_config.engine_options.engine_type
                    )
                    self._validate_engine_allowed(
                        engine_type, self.config.allowed_vlm_engines
                    )
                return request.vlm_pipeline_custom_config

            # If it's a dict, convert it to VlmConvertOptions
            if isinstance(request.vlm_pipeline_custom_config, dict):
                config_dict = request.vlm_pipeline_custom_config.copy()

                # Validate engine is allowed
                if self.config.allowed_vlm_engines is not None:
                    engine_options_dict = config_dict.get("engine_options", {})
                    engine_type = engine_options_dict.get("engine_type", "")
                    self._validate_engine_allowed(
                        engine_type, self.config.allowed_vlm_engines
                    )

                # Instantiate the correct engine options class
                if "engine_options" in config_dict and isinstance(
                    config_dict["engine_options"], dict
                ):
                    config_dict["engine_options"] = self._instantiate_engine_options(
                        config_dict["engine_options"]
                    )

                # Convert dict to VlmConvertOptions
                return VlmConvertOptions.model_validate(config_dict)

            # Should not reach here, but handle gracefully
            raise ValueError(
                f"Invalid vlm_pipeline_custom_config type: {type(request.vlm_pipeline_custom_config)}"
            )

        # Option 3: No new-style config specified
        return None

    def _parse_picture_description_options(
        self, request: ConvertDocumentsOptions
    ) -> Optional[Any]:
        """Parse picture description options from preset OR custom config."""
        if request.picture_description_custom_config:
            self._validate_custom_config_allowed("picture_description")

            # If it's already a PictureDescriptionVlmEngineOptions object, validate and return
            if isinstance(
                request.picture_description_custom_config,
                PictureDescriptionVlmEngineOptions,
            ):
                if self.config.allowed_picture_description_engines is not None:
                    engine_type = request.picture_description_custom_config.engine_options.engine_type
                    self._validate_engine_allowed(
                        engine_type, self.config.allowed_picture_description_engines
                    )
                return request.picture_description_custom_config

            # If it's a dict, convert it to PictureDescriptionVlmEngineOptions
            if isinstance(request.picture_description_custom_config, dict):
                config_dict = request.picture_description_custom_config.copy()

                if self.config.allowed_picture_description_engines is not None:
                    engine_options_dict = config_dict.get("engine_options", {})
                    engine_type = engine_options_dict.get("engine_type", "")
                    self._validate_engine_allowed(
                        engine_type, self.config.allowed_picture_description_engines
                    )

                # Instantiate the correct engine options class
                if "engine_options" in config_dict and isinstance(
                    config_dict["engine_options"], dict
                ):
                    config_dict["engine_options"] = self._instantiate_engine_options(
                        config_dict["engine_options"]
                    )

                return PictureDescriptionVlmEngineOptions.model_validate(config_dict)

            raise ValueError(
                f"Invalid picture_description_custom_config type: {type(request.picture_description_custom_config)}"
            )

        # Only use the engine-based path when no legacy field is set; if
        # picture_description_local / picture_description_api is provided the
        # caller intends the legacy branch, so let _apply_*_pipeline_options
        # handle it there instead.
        legacy_set = (
            request.picture_description_local is not None
            or request.picture_description_api is not None
        )
        if not legacy_set and (
            request.picture_description_preset or request.do_picture_description
        ):
            preset_id = request.picture_description_preset or "default"
            return self._get_options_from_preset(
                preset_id,
                self.picture_description_preset_registry,
                "Picture description",
                self.config.allowed_picture_description_engines,
                PictureDescriptionVlmEngineOptions.from_preset,
                PictureDescriptionVlmEngineOptions,
            )

        return None

    def _parse_code_formula_options(
        self, request: ConvertDocumentsOptions
    ) -> Optional[Any]:
        """Parse code/formula options from preset OR custom config."""
        if request.code_formula_custom_config:
            self._validate_custom_config_allowed("code_formula")

            # If it's already a CodeFormulaVlmOptions object, validate and return
            if isinstance(request.code_formula_custom_config, CodeFormulaVlmOptions):
                if self.config.allowed_code_formula_engines is not None:
                    engine_type = (
                        request.code_formula_custom_config.engine_options.engine_type
                    )
                    self._validate_engine_allowed(
                        engine_type, self.config.allowed_code_formula_engines
                    )
                return request.code_formula_custom_config

            # If it's a dict, convert it to CodeFormulaVlmOptions
            if isinstance(request.code_formula_custom_config, dict):
                config_dict = request.code_formula_custom_config.copy()

                if self.config.allowed_code_formula_engines is not None:
                    engine_options_dict = config_dict.get("engine_options", {})
                    engine_type = engine_options_dict.get("engine_type", "")
                    self._validate_engine_allowed(
                        engine_type, self.config.allowed_code_formula_engines
                    )

                # Instantiate the correct engine options class
                if "engine_options" in config_dict and isinstance(
                    config_dict["engine_options"], dict
                ):
                    config_dict["engine_options"] = self._instantiate_engine_options(
                        config_dict["engine_options"]
                    )

                return CodeFormulaVlmOptions.model_validate(config_dict)

            raise ValueError(
                f"Invalid code_formula_custom_config type: {type(request.code_formula_custom_config)}"
            )

        if (
            request.code_formula_preset
            or request.do_code_enrichment
            or request.do_formula_enrichment
        ):
            preset_id = request.code_formula_preset or "default"
            return self._get_options_from_preset(
                preset_id,
                self.code_formula_preset_registry,
                "Code/formula",
                self.config.allowed_code_formula_engines,
                CodeFormulaVlmOptions.from_preset,
                CodeFormulaVlmOptions,
            )

        return None

    def _parse_chart_extraction_options(
        self, request: ConvertDocumentsOptions
    ) -> Optional[ChartExtractionVlmEngineOptions]:
        """Parse chart extraction options from preset OR custom config."""
        if request.chart_extraction_custom_config:
            self._validate_custom_config_allowed("chart_extraction")

            # If it's already a ChartExtractionVlmEngineOptions object, validate and return
            if isinstance(
                request.chart_extraction_custom_config,
                ChartExtractionVlmEngineOptions,
            ):
                if self.config.allowed_chart_extraction_engines is not None:
                    engine_type = request.chart_extraction_custom_config.engine_options.engine_type
                    self._validate_engine_allowed(
                        engine_type, self.config.allowed_chart_extraction_engines
                    )
                return request.chart_extraction_custom_config

            # If it's a dict, convert it to ChartExtractionVlmEngineOptions
            if isinstance(request.chart_extraction_custom_config, dict):
                config_dict = request.chart_extraction_custom_config.copy()

                if self.config.allowed_chart_extraction_engines is not None:
                    engine_options_dict = config_dict.get("engine_options", {})
                    engine_type = engine_options_dict.get("engine_type", "")
                    self._validate_engine_allowed(
                        engine_type, self.config.allowed_chart_extraction_engines
                    )

                # Instantiate the correct engine options class
                if "engine_options" in config_dict and isinstance(
                    config_dict["engine_options"], dict
                ):
                    config_dict["engine_options"] = self._instantiate_engine_options(
                        config_dict["engine_options"]
                    )

                return ChartExtractionVlmEngineOptions.model_validate(config_dict)

            raise ValueError(
                f"Invalid chart_extraction_custom_config type: {type(request.chart_extraction_custom_config)}"
            )

        if request.chart_extraction_preset or request.do_chart_extraction:
            preset_id = request.chart_extraction_preset or "default"
            return self._get_options_from_preset(
                preset_id,
                self.chart_extraction_preset_registry,
                "Chart extraction",
                self.config.allowed_chart_extraction_engines,
                ChartExtractionVlmEngineOptions.from_preset,
                ChartExtractionVlmEngineOptions,
            )

        return None

    def parse_chunking_options(
        self, request: ConvertDocumentsOptions
    ) -> ChunkingOptionType | None:
        if request.chunking_options is not None:
            return request.chunking_options

        preset_id = request.chunking_preset or "default"
        preset_info = self.chunking_preset_registry.get(preset_id)
        if preset_info is None:
            allowed = ", ".join(self.chunking_preset_registry.keys())
            raise ValueError(
                f"Chunking preset '{preset_id}' is not allowed. Allowed presets: {allowed}"
            )

        if preset_info["source"] == "custom":
            result = preset_info["options"]
        else:
            resolved_preset_id = preset_info["preset_id"]
            result = CHUNKING_PRESETS[resolved_preset_id].model_copy(deep=True)

        # Clear preset first so the mutual-exclusion validator doesn't fire
        # when we subsequently assign chunking_options.
        request.chunking_preset = None
        request.chunking_options = result
        return result

    def _parse_table_structure_options(self, request: ConvertDocumentsOptions) -> Any:
        """Parse table structure options - preset OR custom config OR legacy fields."""

        # Option 1: Custom config takes highest precedence
        if request.table_structure_custom_config:
            self._validate_custom_config_allowed("table_structure")

            config_dict = request.table_structure_custom_config.copy()
            kind = config_dict.get("kind")

            if not kind:
                raise ValueError(
                    "table_structure_custom_config must include a 'kind' field "
                    "specifying which table structure implementation to use."
                )

            # Validate kind is allowed (pre-filter before factory)
            self._validate_kind_allowed(
                kind,
                self.config.allowed_table_structure_kinds,
                self.config.default_table_structure_kind,
                "table_structure",
            )

            # Validate kind is available from factory
            self._validate_kind_available(
                kind, self.available_table_structure_kinds, "table_structure"
            )

            # Create options using factory with custom config
            return self.table_structure_factory.create_options(
                kind=kind, **{k: v for k, v in config_dict.items() if k != "kind"}
            )

        # Option 2: Preset (recommended)
        # Check if preset is explicitly provided OR if we should use default
        # (when no custom config and no legacy fields are non-default)
        use_preset = request.table_structure_preset is not None

        # If no preset specified, check if legacy fields are default
        if not use_preset:
            # Use preset if legacy fields are at their defaults
            legacy_is_default = (
                request.table_mode == TableStructureOptions().mode
                and request.table_cell_matching
                == TableStructureOptions().do_cell_matching
            )
            use_preset = legacy_is_default

        if use_preset:
            preset_id = request.table_structure_preset or "default"

            # Resolve "default" to the actual preset
            if preset_id == "default":
                preset_id = self.config.default_table_structure_preset

            preset_info = self.table_structure_preset_registry.get(preset_id)
            if not preset_info:
                raise ValueError(f"Unknown table structure preset: {preset_id}")

            # All presets are now "custom" source (built-in or user-defined)
            # Process through factory
            if preset_info["source"] != "custom":
                raise ValueError(f"Preset '{preset_id}' has invalid source")

            config_dict = preset_info["options"].copy()
            kind = config_dict.get("kind")

            if not kind:
                raise ValueError(f"Preset '{preset_id}' must include a 'kind' field")

            # Validate kind is allowed and available
            self._validate_kind_allowed(
                kind,
                self.config.allowed_table_structure_kinds,
                self.config.default_table_structure_kind,
                "table_structure",
            )
            self._validate_kind_available(
                kind, self.available_table_structure_kinds, "table_structure"
            )

            # Create options using factory with preset config
            table_options = self.table_structure_factory.create_options(
                kind=kind, **{k: v for k, v in config_dict.items() if k != "kind"}
            )

            return table_options

        # Option 3: Legacy fields (backward compatibility)
        # Resolve the base kind + options from the configured default preset
        # so a non-default default_table_structure_preset is honored, then
        # apply only non-default legacy fields as sparse overrides. Explicit
        # presets (Option 2) are unaffected and still ignore legacy fields.
        preset_id = self.config.default_table_structure_preset
        preset_info = self.table_structure_preset_registry.get(preset_id)
        if not preset_info:
            raise ValueError(f"Unknown table structure preset: {preset_id}")
        if preset_info["source"] != "custom":
            raise ValueError(f"Preset '{preset_id}' has invalid source")

        config_dict = preset_info["options"].copy()
        kind = config_dict.get("kind")
        if not kind:
            raise ValueError(f"Preset '{preset_id}' must include a 'kind' field")

        self._validate_kind_allowed(
            kind,
            self.config.allowed_table_structure_kinds,
            self.config.default_table_structure_kind,
            "table_structure",
        )
        self._validate_kind_available(
            kind, self.available_table_structure_kinds, "table_structure"
        )

        # Build kwargs from the preset base, overriding only with non-default
        # legacy parameters to avoid passing unsupported parameters to kinds
        # that don't support them
        kwargs: dict[str, Any] = {k: v for k, v in config_dict.items() if k != "kind"}
        default_table_options = TableStructureOptions()

        if request.table_mode != default_table_options.mode:
            kwargs["mode"] = TableFormerMode(request.table_mode)

        if request.table_cell_matching != default_table_options.do_cell_matching:
            kwargs["do_cell_matching"] = request.table_cell_matching

        return self.table_structure_factory.create_options(kind=kind, **kwargs)

    def _parse_layout_options(self, request: ConvertDocumentsOptions) -> Any:
        """Parse layout options - preset OR custom config."""

        def _create_options_from_preset(preset_id: str) -> Any:
            preset_info = self.layout_preset_registry.get(preset_id)
            if not preset_info:
                raise ValueError(f"Unknown layout preset: {preset_id}")

            if preset_info["source"] == "custom":
                config_dict = preset_info["options"].copy()
                kind = config_dict.get("kind")
                if not kind:
                    raise ValueError(
                        f"Preset '{preset_id}' must include a 'kind' field"
                    )

                self._validate_kind_allowed(
                    kind,
                    self.config.allowed_layout_kinds,
                    self.config.default_layout_kind,
                    "layout",
                )
                self._validate_kind_available(
                    kind, self.available_layout_kinds, "layout"
                )

                return self.layout_factory.create_options(
                    kind=kind, **{k: v for k, v in config_dict.items() if k != "kind"}
                )

            # Docling preset - use preset_id (which is the kind)
            docling_preset_id = preset_info["preset_id"]
            return self.layout_factory.create_options(kind=docling_preset_id)

        # Option 1: Preset (recommended)
        if request.layout_preset:
            return _create_options_from_preset(request.layout_preset)

        # Option 2: Custom config (existing logic)
        if request.layout_custom_config:
            self._validate_custom_config_allowed("layout")

            config_dict = request.layout_custom_config.copy()
            kind = config_dict.get("kind")
            if not kind:
                raise ValueError(
                    "layout_custom_config must include a 'kind' field "
                    "specifying which layout implementation to use."
                )

            self._validate_kind_allowed(
                kind,
                self.config.allowed_layout_kinds,
                self.config.default_layout_kind,
                "layout",
            )
            self._validate_kind_available(kind, self.available_layout_kinds, "layout")

            return self.layout_factory.create_options(
                kind=kind, **{k: v for k, v in config_dict.items() if k != "kind"}
            )

        # Option 3: Use default
        return _create_options_from_preset("default")

    def _parse_picture_classification_options(
        self, request: ConvertDocumentsOptions
    ) -> Any:
        """Parse picture classification options - preset OR custom config."""
        from docling.datamodel.picture_classification_options import (
            DocumentPictureClassifierOptions,
        )

        def _create_options_from_preset(preset_id: str) -> Any:
            """Create picture classification options from a preset ID."""
            preset_info = self.picture_classification_preset_registry.get(preset_id)
            if not preset_info:
                raise ValueError(f"Unknown picture classification preset: {preset_id}")

            if preset_info["source"] == "custom":
                # Custom preset from manager config - stored as complete options dict
                result = preset_info["options"]

                # Custom presets return raw dicts - convert to DocumentPictureClassifierOptions
                if isinstance(result, dict):
                    return DocumentPictureClassifierOptions.model_validate(result)

                return result
            else:
                # Docling preset - use preset_id
                # Note: When PictureClassificationFactory is available, use:
                # preset_id = preset_info["preset_id"]
                # return self.picture_classification_factory.create_options_from_preset(preset_id)
                # For now, return None as factory is not yet available
                return None

        # Option 1: Preset (recommended)
        if request.picture_classification_preset:
            return _create_options_from_preset(request.picture_classification_preset)

        # Option 2: Custom config
        if request.picture_classification_custom_config:
            self._validate_custom_config_allowed("picture_classification")

            # Custom config is passed directly as options
            return request.picture_classification_custom_config

        # Option 3: Use default if do_picture_classification is enabled
        if request.do_picture_classification:
            return _create_options_from_preset("default")

        return None

    def _parse_ocr_options(self, request: ConvertDocumentsOptions) -> OcrOptions:
        """Parse OCR options - preset OR custom config."""

        # Option 1: Preset (recommended, includes deprecated ocr_engine via validator)
        # "auto" is the default sentinel — if ocr_custom_config is also set, defer to Option 2.
        if request.ocr_preset and not (
            request.ocr_preset == "auto" and request.ocr_custom_config
        ):
            preset_info = self.ocr_preset_registry.get(request.ocr_preset)
            if not preset_info:
                raise ValueError(f"Unknown OCR preset: {request.ocr_preset}")

            ocr_options: OcrOptions
            if preset_info["source"] == "custom":
                config_dict = dict(preset_info["options"])
                kind = config_dict.get("kind")

                if not kind or not isinstance(kind, str):
                    raise ValueError(
                        f"Preset '{request.ocr_preset}' must include a 'kind' field"
                    )

                self._validate_kind_allowed(
                    kind,
                    self.config.allowed_ocr_kinds,
                    self.config.default_ocr_kind,
                    "OCR",
                )
                self._validate_kind_available(kind, self.available_ocr_kinds, "OCR")

                try:
                    ocr_options = self.ocr_factory.create_options(  # type: ignore[assignment]
                        kind=kind,
                        force_full_page_ocr=request.force_ocr,
                        **{k: v for k, v in config_dict.items() if k != "kind"},
                    )
                except ImportError as err:
                    raise ImportError(
                        f"The requested OCR engine (preset={request.ocr_preset}) "
                        "is not available on this system. Please choose another OCR engine "
                        "or contact your system administrator.\n"
                        f"{err}"
                    )
            else:
                # Docling preset - use preset_id (which is the kind)
                kind = preset_info["preset_id"]

                # Validate kind is allowed and available
                self._validate_kind_allowed(
                    kind,
                    self.config.allowed_ocr_kinds,
                    self.config.default_ocr_kind,
                    "OCR",
                )
                self._validate_kind_available(kind, self.available_ocr_kinds, "OCR")

                try:
                    ocr_options = self.ocr_factory.create_options(  # type: ignore[assignment]
                        kind=kind,
                        force_full_page_ocr=request.force_ocr,
                    )
                except ImportError as err:
                    raise ImportError(
                        f"The requested OCR engine (preset={request.ocr_preset}) "
                        "is not available on this system. Please choose another OCR engine "
                        "or contact your system administrator.\n"
                        f"{err}"
                    )

            # Apply ocr_lang if specified (overrides preset)
            if request.ocr_lang is not None:
                ocr_options.lang = request.ocr_lang  # type: ignore[attr-defined]

            return ocr_options

        # Option 2: Custom config
        if request.ocr_custom_config:
            self._validate_custom_config_allowed("ocr")

            config_dict = request.ocr_custom_config.copy()
            kind_value = config_dict.get("kind")

            if not kind_value or not isinstance(kind_value, str):
                raise ValueError(
                    "ocr_custom_config must include a 'kind' field "
                    "specifying which OCR engine to use."
                )

            # Validate kind is allowed and available
            self._validate_kind_allowed(
                kind_value,
                self.config.allowed_ocr_kinds,
                self.config.default_ocr_kind,
                "OCR",
            )
            self._validate_kind_available(kind_value, self.available_ocr_kinds, "OCR")

            try:
                return self.ocr_factory.create_options(  # type: ignore[return-value]
                    kind=kind_value,
                    force_full_page_ocr=request.force_ocr,
                    **{k: v for k, v in config_dict.items() if k != "kind"},
                )
            except ImportError as err:
                raise ImportError(
                    f"The requested OCR engine (kind={kind_value}) "
                    "is not available on this system. Please choose another OCR engine "
                    "or contact your system administrator.\n"
                    f"{err}"
                )

        # Option 3: Use default (should not reach here due to default="auto")
        return self.ocr_factory.create_options(  # type: ignore[return-value]
            kind=self.config.default_ocr_kind,
            force_full_page_ocr=request.force_ocr,
        )

    def get_converter(self, pdf_format_option: PdfFormatOption) -> DocumentConverter:
        with self._cache_lock:
            options_hash = _hash_pdf_format_option(pdf_format_option)
            self._options_map[options_hash] = pdf_format_option
            converter = self._get_converter_from_hash(options_hash)
        return converter

    def _parse_standard_pdf_opts(
        self, request: ConvertDocumentsOptions, artifacts_path: Optional[Path]
    ) -> PdfPipelineOptions:
        # === NEW APPROACH for OCR with full custom config support ===
        ocr_options = self._parse_ocr_options(request)

        pipeline_options = PdfPipelineOptions(
            artifacts_path=artifacts_path,
            allow_external_plugins=self.config.allow_external_plugins,
            enable_remote_services=self.config.enable_remote_services,
            document_timeout=request.document_timeout,
            do_ocr=request.do_ocr,
            ocr_options=ocr_options,
            do_table_structure=request.do_table_structure,
            do_code_enrichment=request.do_code_enrichment,
            do_formula_enrichment=request.do_formula_enrichment,
            do_picture_classification=request.do_picture_classification,
            do_chart_extraction=request.do_chart_extraction,
            do_picture_description=request.do_picture_description,
        )
        # === NEW KIND/PRESET-BASED APPROACH for Table Structure ===
        pipeline_options.table_structure_options = self._parse_table_structure_options(
            request
        )

        # === NEW PRESET/KIND-BASED APPROACH for Layout ===
        # Always parse layout options (will use default if no preset/custom config)
        pipeline_options.layout_options = self._parse_layout_options(request)

        # === NEW PRESET/KIND-BASED APPROACH for Picture Classification ===
        picture_classification_options = self._parse_picture_classification_options(
            request
        )
        if picture_classification_options is not None:
            pipeline_options.picture_classification_options = (
                picture_classification_options
            )

        # Which images to generate is controlled explicitly by include_images
        # (picture/element images) and include_page_images (full-page images).
        # How they are serialized (embedded/referenced/placeholder) is a separate
        # concern handled at export time via image_export_mode.
        pipeline_options.generate_picture_images = request.include_images
        pipeline_options.generate_page_images = request.include_page_images

        if request.include_images or request.include_page_images:
            if request.images_scale:
                pipeline_options.images_scale = request.images_scale

        # === NEW ENGINE-BASED APPROACH for Picture Description ===
        new_picture_desc_options = self._parse_picture_description_options(request)
        if new_picture_desc_options is not None:
            pipeline_options.picture_description_options = new_picture_desc_options
        else:
            # === LEGACY APPROACH for Picture Description ===
            if request.picture_description_local is not None:
                pipeline_options.picture_description_options = (
                    PictureDescriptionVlmOptions.model_validate(
                        request.picture_description_local.model_dump()
                    )
                )

            if request.picture_description_api is not None:
                pipeline_options.picture_description_options = (
                    PictureDescriptionApiOptions.model_validate(
                        request.picture_description_api.model_dump()
                    )
                )

        # Set picture area threshold (common to both approaches)
        if pipeline_options.picture_description_options is not None:
            pipeline_options.picture_description_options.picture_area_threshold = (
                request.picture_description_area_threshold
            )

        # === NEW ENGINE-BASED APPROACH for Code Formula ===
        new_code_formula_options = self._parse_code_formula_options(request)
        if new_code_formula_options is not None:
            pipeline_options.code_formula_options = new_code_formula_options

        # === NEW ENGINE-BASED APPROACH for Chart Extraction ===
        new_chart_extraction_options = self._parse_chart_extraction_options(request)
        if new_chart_extraction_options is not None:
            pipeline_options.chart_extraction_options = new_chart_extraction_options

        # `do_pdf_heading_hierarchy` is the request-level switch, while the nested
        # options carry only the fine-tuning, so the pipeline's own `enabled` flag
        # is derived from the switch here.
        pipeline_options.heading_hierarchy_options = (
            request.pdf_heading_hierarchy_options.model_copy(
                update={"enabled": request.do_pdf_heading_hierarchy}, deep=True
            )
        )
        # Style-based inference reads the parsed PDF cells, which the pipeline drops
        # after assembly unless they are explicitly retained. Without them docling
        # silently skips the style signal, so opt in on the caller's behalf.
        if (
            request.do_pdf_heading_hierarchy
            and request.pdf_heading_hierarchy_options.use_style
        ):
            pipeline_options.generate_parsed_pages = True

        # Forward the definition of the following attributes, if they are not none
        for attr in (
            "queue_max_size",
            "ocr_batch_size",
            "layout_batch_size",
            "table_batch_size",
            "batch_polling_interval_seconds",
        ):
            if value := getattr(self.config, attr):
                setattr(pipeline_options, attr, value)

        return pipeline_options

    def _parse_backend(
        self, request: ConvertDocumentsOptions
    ) -> type[PdfDocumentBackend]:
        pdf_backend = normalize_pdf_backend(request.pdf_backend)
        if pdf_backend == PdfBackend.DOCLING_PARSE:
            backend: type[PdfDocumentBackend] = DoclingParseDocumentBackend
        elif pdf_backend == PdfBackend.THREADED_DOCLING_PARSE:
            backend = ThreadedDoclingParseDocumentBackend
        elif pdf_backend == PdfBackend.PYPDFIUM2:
            backend = PyPdfiumDocumentBackend
        else:
            raise RuntimeError(f"Unexpected PDF backend type {request.pdf_backend}")

        return backend

    def _parse_vlm_pdf_opts(
        self, request: ConvertDocumentsOptions, artifacts_path: Optional[Path]
    ) -> VlmPipelineOptions:
        pipeline_options = VlmPipelineOptions(
            artifacts_path=artifacts_path,
            document_timeout=request.document_timeout,
            enable_remote_services=self.config.enable_remote_services,
        )

        # === NEW ENGINE-BASED APPROACH ===
        # Try new preset/custom config approach first
        new_vlm_options = self._parse_vlm_options(request)
        if new_vlm_options is not None:
            pipeline_options.vlm_options = new_vlm_options
        else:
            # === LEGACY APPROACH (Backwards Compatibility) ===
            # Fall back to legacy configuration
            if request.vlm_pipeline_model in (
                None,
                vlm_model_specs.VlmModelType.GRANITEDOCLING,
            ):
                pipeline_options.vlm_options = (
                    vlm_model_specs.GRANITEDOCLING_TRANSFORMERS
                )
                if sys.platform == "darwin":
                    try:
                        import mlx_vlm  # noqa: F401

                        pipeline_options.vlm_options = (
                            vlm_model_specs.GRANITEDOCLING_MLX
                        )
                    except ImportError:
                        _log.warning(
                            "To run GraniteDocling faster, please install mlx-vlm:\n"
                            "pip install mlx-vlm"
                        )

            elif (
                request.vlm_pipeline_model
                == vlm_model_specs.VlmModelType.GRANITE_VISION
            ):
                pipeline_options.vlm_options = (
                    vlm_model_specs.GRANITE_VISION_TRANSFORMERS
                )

            elif (
                request.vlm_pipeline_model
                == vlm_model_specs.VlmModelType.GRANITE_VISION_OLLAMA
            ):
                pipeline_options.vlm_options = vlm_model_specs.GRANITE_VISION_OLLAMA

            if request.vlm_pipeline_model_local is not None:
                pipeline_options.vlm_options = InlineVlmOptions.model_validate(
                    request.vlm_pipeline_model_local.model_dump()
                )

            if request.vlm_pipeline_model_api is not None:
                pipeline_options.vlm_options = ApiVlmOptions.model_validate(
                    request.vlm_pipeline_model_api.model_dump()
                )

        # Picture classification and description (common to both approaches)
        pipeline_options.do_picture_classification = request.do_picture_classification
        pipeline_options.do_picture_description = request.do_picture_description

        # Explicit image-generation control, consistent with the standard pipeline.
        # (VlmPipelineOptions defaults generate_page_images=True, which would
        # otherwise emit page images regardless of the caller's intent.)
        pipeline_options.generate_picture_images = request.include_images
        pipeline_options.generate_page_images = request.include_page_images
        if request.include_images or request.include_page_images:
            if request.images_scale:
                pipeline_options.images_scale = request.images_scale

        # === NEW ENGINE-BASED APPROACH for Picture Description ===
        new_picture_desc_options = self._parse_picture_description_options(request)
        if new_picture_desc_options is not None:
            pipeline_options.picture_description_options = new_picture_desc_options
        else:
            # === LEGACY APPROACH for Picture Description ===
            if request.picture_description_local is not None:
                pipeline_options.picture_description_options = (
                    PictureDescriptionVlmOptions.model_validate(
                        request.picture_description_local.model_dump()
                    )
                )

            if request.picture_description_api is not None:
                pipeline_options.picture_description_options = (
                    PictureDescriptionApiOptions.model_validate(
                        request.picture_description_api.model_dump()
                    )
                )

        # Set picture area threshold (common to both approaches)
        if pipeline_options.picture_description_options is not None:
            pipeline_options.picture_description_options.picture_area_threshold = (
                request.picture_description_area_threshold
            )

        # Note: VlmPipelineOptions does not support code_formula_options
        # Code/formula enrichment is only available in the standard PDF pipeline

        return pipeline_options

    # Computes the PDF pipeline options and returns the PdfFormatOption and its hash
    def get_pdf_pipeline_opts(
        self,
        request: ConvertDocumentsOptions,
    ) -> PdfFormatOption:
        artifacts_path: Optional[Path] = None
        if self.config.artifacts_path is not None:
            expanded_path = self.config.artifacts_path.expanduser()
            if str(expanded_path.absolute()) == "":
                _log.info(
                    "artifacts_path is an empty path, model weights will be downloaded "
                    "at runtime."
                )
                artifacts_path = None
            elif expanded_path.is_dir():
                _log.info(
                    "artifacts_path is set to a valid directory. "
                    "No model weights will be downloaded at runtime."
                )
                artifacts_path = expanded_path
            else:
                _log.warning(
                    "artifacts_path is set to an invalid directory. "
                    "The system will download the model weights at runtime."
                )
                artifacts_path = None
        else:
            _log.info(
                "artifacts_path is unset. "
                "The system will download the model weights at runtime."
            )

        pipeline = self._resolve_pipeline(request)
        pipeline_options: Union[PdfPipelineOptions, VlmPipelineOptions]
        if pipeline == ProcessingPipeline.STANDARD:
            pipeline_options = self._parse_standard_pdf_opts(request, artifacts_path)
            backend = self._parse_backend(request)
            pdf_format_option = PdfFormatOption(
                pipeline_options=pipeline_options,
                backend=backend,
            )

        elif pipeline == ProcessingPipeline.VLM:
            pipeline_options = self._parse_vlm_pdf_opts(request, artifacts_path)
            backend = self._parse_backend(request)
            pdf_format_option = PdfFormatOption(
                pipeline_cls=VlmPipeline,
                pipeline_options=pipeline_options,
                backend=backend,
            )
        else:
            raise NotImplementedError(f"The pipeline {pipeline} is not implemented.")

        return pdf_format_option

    def convert_documents(
        self,
        sources: Iterable[Union[Path, str, DocumentStream]],
        options: ConvertDocumentsOptions,
        headers: Optional[dict[str, Any]] = None,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> Iterable[ConversionResult]:
        # Everything up to and including initialize_pipeline() is converter
        # *setup*: it depends only on the request options and artifacts_path, not
        # on any document (convert_all() below is lazy -- document data is only
        # touched when the caller iterates the result). A failure here is
        # therefore request-wide, not per-document. Tag it by type so lifecycle
        # owners classify it structurally instead of sniffing the error text.
        try:
            self.parse_chunking_options(options)
            pdf_format_option = self.get_pdf_pipeline_opts(options)
            converter = self.get_converter(pdf_format_option)
            with self._cache_lock:
                converter.initialize_pipeline(format=InputFormat.PDF)
        except Exception as exc:
            raise PipelineInitializationError(str(exc)) from exc

        results: Iterator[ConversionResult] = converter.convert_all(
            sources,
            headers=headers,
            page_range=normalize_page_range(options.page_range),
            max_file_size=self.config.max_file_size,
            max_num_pages=self.config.max_num_pages,
            raises_on_error=options.abort_on_error,
            progress_callback=progress_callback,
        )

        return results

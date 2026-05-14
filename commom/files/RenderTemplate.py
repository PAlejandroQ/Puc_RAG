from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader


class TemplateRenderer:

    def __init__(
        self,
        templates_folder: str | Path,
        output_path: str | Path
    ):

        self.templates_folder = Path(templates_folder)
        self.output_path = Path(output_path)
        self.output_path.mkdir(parents=True, exist_ok=True)
        self.env = Environment(
            loader=FileSystemLoader(self.templates_folder)
        )

    def render_to_string(
        self,
        template_name: str,
        variables: dict[str, Any]
    ) -> str:

        template = self.env.get_template(template_name)
        return template.render(**variables)

    def render_to_file(
        self,
        template_name: str,
        variables: dict[str, Any],
        output_filename: str
    ) -> Path:

        rendered_content = self.render_to_string(
            template_name=template_name,
            variables=variables
        )

        output_file = self.output_path / output_filename

        output_file.write_text(
            rendered_content,
            encoding="utf-8"
        )

        return output_file
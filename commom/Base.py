from pathlib import Path
from datetime import datetime
import uuid
import requests


class Base:

    __DEFAULT_TIMEOUT = 60*10
    __VALIDATE_SSL = False

    @classmethod
    def _get(cls, url: str, **kwargs):
        """
        Execute a GET request against the PI Web API.

        This method is typically used for endpoints such as Stream or any
        other PI Web API resource requiring a standard GET operation.
        All additional keyword arguments are forwarded directly to
        ``requests.get()``, allowing full customization of the HTTP request.

        Authentication, SSL validation, and timeout handling are applied
        automatically based on the class configuration.

        Parameters
        ----------
        url : str
            The full endpoint URL to send the GET request to.
        **kwargs :
            Additional optional parameters passed directly to ``requests.get()``
            (e.g., ``params``, ``headers``, ``json``, etc.).

        Returns
        -------
        requests.Response
            The HTTP response returned by the PI Web API.
        """
        response = requests.get(
            url,
            stream=True,
            verify=cls.__VALIDATE_SSL,
            timeout=cls.__DEFAULT_TIMEOUT,
            **kwargs
        )
        return response

    @classmethod
    def _post(cls, url: str, **kwargs):
        """
        Execute a POST request against the PI Web API.

        This method is commonly used for endpoints such as Batch or any
        other PI Web API resource requiring a POST operation.
        All additional keyword arguments are forwarded directly to
        ``requests.post()``, ensuring full flexibility for the HTTP request.

        Authentication, SSL validation, and timeout handling are applied
        automatically based on the class configuration.

        Parameters
        ----------
        url : str
            The full endpoint URL to send the POST request to.
        **kwargs :
            Additional optional parameters passed directly to ``requests.post()``
            (e.g., ``data``, ``json``, ``headers``, etc.).

        Returns
        -------
        requests.Response
            The HTTP response returned by the PI Web API.
        """
        response = requests.post(
            url,
            stream=True,
            verify=cls.__VALIDATE_SSL,
            timeout=cls.__DEFAULT_TIMEOUT,
            **kwargs
        )
        return response

    @staticmethod
    def _init_runfolder(run_folder):
        if run_folder is None:
            workspace = Path('.') / "raw"
            run_folder = workspace / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        if not isinstance(run_folder, Path):
            run_folder = Path(run_folder)
        run_folder.mkdir(parents=True, exist_ok=True)
        return run_folder
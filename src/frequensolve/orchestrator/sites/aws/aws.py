"""FrequenSol cloud execution site backed by Cognito, AppSync, S3, and managed Slurm."""

import getpass
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import uuid
import warnings
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Dict, Iterable, List, Optional, Sequence, TypeVar, Union

from frequensolve._optional import optional_dependency_error
from frequensolve.orchestrator.sites.aws.cache_paths import (
    cloud_config_cache_path,
    legacy_config_cache_path,
)
from frequensolve.orchestrator.sites.aws.execution_profile import (
    ManagedExecutionProfile,
)
from frequensolve.orchestrator.sites.aws.plans import ExecutionPlanningMixin
from frequensolve.orchestrator.sites.execution import normalize_execution_state

try:
    import boto3
    import requests
    from botocore.exceptions import ClientError
except ModuleNotFoundError as exc:
    raise optional_dependency_error(
        "AWSSite",
        extra="cloud",
        dependencies=("boto3", "botocore", "requests"),
        error=exc,
    ) from exc

from frequensolve.orchestrator.sites.base import (
    POSTPROCESS_ARTIFACT_ROLES,
    BaseSite,
    JobStatus,
    RunHandle,
    _result_relative_paths,
)
from frequensolve.orchestrator.sites.config import BaseSiteConfig
from frequensolve.orchestrator.sites.remote_catalog import validate_remote_task_catalog
from frequensolve.orchestrator.utils.environment import build_subprocess_environment
from frequensolve.seismic.traces import TraceDataset
from frequensolve.simulation.artifact_catalog import CombinedArtifactCatalog
from frequensolve.simulation.artifact_contract import (
    ArtifactCatalog,
    ArtifactContractError,
    ArtifactRequest,
    OperationResult,
    operation_result_path,
)
from frequensolve.simulation.artifact_transfer import fetch_artifact_payloads
from frequensolve.simulation.jobs import BaseJob, SkipPolicy
from frequensolve.simulation.task_index import TaskIndex
from frequensolve.solver_warnings import (
    SolverWarning,
    read_solver_warnings,
    select_warning_files,
)
from frequensolve.util.atomic import atomic_output_path
from frequensolve.util.setup_logger import init_logger

__all__ = ["AWSSiteConfig", "AWSSite"]

_JobT = TypeVar("_JobT", bound=BaseJob)

# Initialize the logger
logger = init_logger(name=__name__, log_file="/tmp/log/frequensolve/aws.log")


@dataclass
class AWSSiteConfig(BaseSiteConfig):
    """Unified configuration for AWS Site with domain-based setup.

    This class provides configuration for authentication and AWS resource access.
    All configuration is automatically fetched from the domain's public API endpoint.

    Usage:
        # Fetch config from domain
        config = AWSSiteConfig.from_domain('app.frequensol.com')

        # Or use FREQUENSOL_DOMAIN environment variable
        export FREQUENSOL_DOMAIN='app.frequensol.com'
        config = AWSSiteConfig.from_domain()

    Attributes:
        user_pool_id: Cognito user pool ID populated from the cloud domain.
        client_id: Cognito app client ID populated from the cloud domain.
        identity_pool_id: Cognito identity pool ID populated from the cloud domain.
        api_url: GraphQL API endpoint URL.
        domain: Frontend domain used to discover public configuration.
        s3_bucket: S3 bucket for simulation data, populated after authentication.
        region: AWS region used for Cognito and S3 resources.
        s3_prefix: Prefix for organizing simulation data inside the S3 bucket.
        max_duration: Maximum duration users may request for cloud resources.
    """

    # Cognito/API configuration (from domain or env vars)
    user_pool_id: Optional[str] = None
    client_id: Optional[str] = None
    identity_pool_id: Optional[str] = None
    api_url: Optional[str] = None
    domain: Optional[str] = None

    # AWS configuration (auto-populated from stack info)
    s3_bucket: Optional[str] = None

    # Shared configuration
    region: str = "us-east-1"
    s3_prefix: str = ""
    max_duration: Optional[str] = None
    partition: Optional[str] = None
    allow_unverified_compute: Optional[bool] = None
    cluster_id: Optional[str] = None
    execution_resources: Optional[dict[str, int]] = None

    @classmethod
    def from_domain(cls, domain: Optional[str] = None) -> "AWSSiteConfig":
        """Create configuration by fetching from a domain.

        Args:
            domain: Frontend domain (e.g., 'app.frequensol.com', 'localhost:5173')
                   If not provided, will try FREQUENSOL_DOMAIN environment variable.

        Returns:
            AWSSiteConfig instance with Cognito settings populated

        Raises:
            ValueError: If domain is not provided and cannot be inferred
            requests.RequestException: If configuration cannot be fetched
        """
        domain = domain or os.getenv("FREQUENSOL_DOMAIN")
        if not domain:
            raise ValueError(
                "Domain is required. Pass domain parameter or set FREQUENSOL_DOMAIN environment variable."
            )

        # Fetch configuration from domain
        config_data = cls._fetch_config_from_domain(domain)

        # Cache configuration locally
        cls._cache_config(domain, config_data)

        # Create instance from fetched data
        return cls(
            user_pool_id=config_data["auth"]["userPoolId"],
            client_id=config_data["auth"]["clientId"],
            identity_pool_id=config_data["auth"]["identityPoolId"],
            api_url=config_data["api"]["graphqlUrl"],
            region=config_data["region"],
            domain=domain,
        )

    @staticmethod
    def _get_config_cache_path(domain: str) -> Path:
        """Get path to cached configuration file for a domain."""
        return cloud_config_cache_path(domain)

    @staticmethod
    def _read_cached_config(domain: str) -> Optional[dict]:
        """Read cached domain config, migrating the legacy path when present."""
        cache_path = AWSSiteConfig._get_config_cache_path(domain)
        candidates = [cache_path]
        legacy_path = legacy_config_cache_path(domain)
        if legacy_path != cache_path:
            candidates.append(legacy_path)

        for candidate in candidates:
            if not candidate.exists():
                continue
            try:
                with open(candidate, "r") as f:
                    cached_config = json.load(f)
                logger.debug(f"Using cached configuration for {domain}")
                logger.debug(f"Cache path: {candidate}")
                if candidate == legacy_path:
                    AWSSiteConfig._cache_config(domain, cached_config)
                return cached_config
            except (json.JSONDecodeError, IOError) as e:
                logger.debug(f"Failed to read cached config, fetching fresh: {e}")
        return None

    @staticmethod
    def _fetch_config_from_domain(domain: str, force_refresh: bool = False) -> dict:
        """Fetch configuration from a domain's public API endpoint.

        Args:
            domain: Frontend domain
            force_refresh: If True, bypass cache and fetch fresh config

        Returns:
            Configuration dictionary

        Raises:
            requests.RequestException: If fetch fails
        """
        # First check cache (unless force_refresh is True)
        if not force_refresh:
            cached_config = AWSSiteConfig._read_cached_config(domain)
            if cached_config is not None:
                return cached_config

        # Try both HTTPS and HTTP (for local development)
        logger.debug(f"Fetching configuration from {domain}...")
        for protocol in ["https", "http"]:
            url = f"{protocol}://{domain}/api/config.json"
            try:
                logger.debug(f"Trying {url}")
                response = requests.get(url, timeout=10)
                response.raise_for_status()
                config_data = response.json()
                logger.debug(f"✓ Configuration loaded from {domain}")
                return config_data
            except requests.RequestException as e:
                if protocol == "http":  # Last attempt failed
                    raise ValueError(
                        f"Failed to fetch configuration from {domain}. "
                        f"Make sure the domain is correct and accessible. Error: {e}"
                    )
                # Try next protocol
                continue

    @staticmethod
    def _cache_config(domain: str, config_data: dict):
        """Cache configuration locally for faster subsequent access."""
        cache_path = AWSSiteConfig._get_config_cache_path(domain)
        try:
            with open(cache_path, "w") as f:
                json.dump(config_data, f, indent=2)
            logger.debug(f"Cached configuration to {cache_path}")
        except IOError as e:
            logger.debug(f"Failed to cache configuration: {e}")

    def __post_init__(self):
        """Initialize configuration from domain if provided."""
        # If domain is provided but Cognito fields aren't, fetch from domain
        if self.domain and not self.user_pool_id and not self.client_id:
            config_data = self._fetch_config_from_domain(self.domain)
            self.user_pool_id = config_data["auth"]["userPoolId"]
            self.client_id = config_data["auth"]["clientId"]
            self.identity_pool_id = config_data["auth"]["identityPoolId"]
            self.api_url = config_data["api"]["graphqlUrl"]
            self.region = config_data["region"]


from .project_identity import ProjectIdentityMixin, local_identity


class AWSSite(ProjectIdentityMixin, ExecutionPlanningMixin, BaseSite):
    """AWS site for running FrequenSolve simulations.

    Automatically authenticates users and configures AWS resources by simply providing
    your FrequenSol domain. All configuration is discovered automatically.

    Usage:
        # Just provide your domain - everything else is automatic
        site = AWSSite(domain='app.frequensol.com')

        # Or set FREQUENSOL_DOMAIN environment variable once
        export FREQUENSOL_DOMAIN='app.frequensol.com'
        site = AWSSite()

        # Provide credentials to skip interactive prompt
        site = AWSSite(domain='app.frequensol.com', email='user@example.com', password='...')

    What happens automatically:
        1. Fetches configuration from domain (User Pool ID, API URL, etc.)
        2. Authenticates with cached credentials (or prompts for login)
        3. Fetches your infrastructure details (S3 bucket, etc.)
        4. Ready to submit simulations and upload files!

    Background checkpoints (``supports_background_reuse``) are not supported:
    each batch worker stages inputs only from local files and uploads its
    results under a fresh prefix, and checkpoint HDF5 files are never
    transferred by default, so a later worker cannot read a producer's
    checkpoints.
    """

    supports_background_reuse = False

    def remove_result_files(self, job: Any, relative_paths: Iterable[str]) -> None:
        """Validate ``relative_paths``; AWS keeps no reusable result files.

        Uploaded results are immutable per run, so there is nothing to
        remove; see :meth:`BaseSite.remove_result_files` for path rules.
        """

        if _result_relative_paths(relative_paths):
            logger.debug(
                "AWSSite keeps no reusable result files; nothing removed for %s",
                getattr(job, "name", job),
            )

    def __init__(
        self,
        domain: Optional[str] = None,
        email: Optional[str] = None,
        password: Optional[str] = None,
        interactive: bool = False,
        verbose: bool = False,
        force_login: bool = False,
        _credential_profile: Optional[str] = None,
        partition: Optional[str] = None,
        allow_unverified_compute: Optional[bool] = None,
        cluster_id: Optional[str] = None,
        execution_resources: Optional[dict[str, int]] = None,
    ):
        """Initialize AWS site with domain-based authentication.

        Args:
            domain: Frontend domain (e.g., 'app.frequensol.com', 'localhost:5173').
                   If not provided, will try FREQUENSOL_DOMAIN environment variable.
            email: User email. Required when cached tokens are unavailable unless
                interactive is True.
            password: User password. Required when cached tokens are unavailable unless
                interactive is True.
            interactive: If True, prompt for missing credentials. Defaults to False so
                library code never blocks unexpectedly.
            verbose: If True, print user-facing status messages in addition to logs.
            force_login: If True, skip a valid cached login and authenticate again.
                The existing cache is replaced only after authentication succeeds.
            _credential_profile: Internal profile name supplied by ``fs.Site()``
                so cached credentials stay isolated across configured sites.

        Raises:
            ValueError: If domain cannot be determined or authentication fails.
            RuntimeError: If infrastructure is not deployed or stack info cannot be fetched.
        """
        from frequensolve.orchestrator.sites.aws.cognito import CognitoAuth
        from frequensolve.orchestrator.sites.aws.graphql_client import GraphQLClient

        self.verbose = verbose
        self._site_profile = _credential_profile
        profile_values = {
            name: value
            for name, value in {
                "partition": partition,
                "allow_unverified_compute": allow_unverified_compute,
                "cluster_id": cluster_id,
                "execution_resources": execution_resources,
            }.items()
            if value is not None
        }
        if profile_values and _credential_profile is None:
            raise ValueError(
                "Managed Cloud execution settings may only be loaded from a "
                "named site.toml profile via fs.Site(profile=...)"
            )
        self._explicit_execution_resources = execution_resources is not None
        self.execution_profile = ManagedExecutionProfile.from_mapping(profile_values)

        # Load configuration from domain
        self._emit(
            f"Loading AWS configuration for {domain or os.getenv('FREQUENSOL_DOMAIN')}"
        )
        config = AWSSiteConfig.from_domain(domain)
        config.partition = self.execution_profile.partition
        config.allow_unverified_compute = (
            self.execution_profile.allow_unverified_compute
        )
        config.cluster_id = self.execution_profile.cluster_id
        config.execution_resources = dict(self.execution_profile.execution_resources)

        # Store domain for potential config refresh
        if domain is None:
            domain = os.getenv("FREQUENSOL_DOMAIN") or config.domain

        # Initialize authentication
        auth = CognitoAuth(
            user_pool_id=config.user_pool_id,
            client_id=config.client_id,
            identity_pool_id=config.identity_pool_id,
            region=config.region,
            profile_name=_credential_profile,
            domain=domain or config.domain,
            expected_email=email,
        )

        # Try to use cached tokens first
        auth_successful = False
        max_retries = 1  # Allow one retry with fresh config

        for attempt in range(max_retries + 1):
            try:
                if force_login:
                    raise ValueError("A fresh Cloud login was explicitly requested.")
                cached_tokens = auth.get_cached_tokens()
                identity_reader = getattr(auth, "cached_identity", None)
                identity = (
                    identity_reader(cached_tokens) if callable(identity_reader) else {}
                )
                identity_details = ", ".join(
                    f"{name}={value}" for name, value in identity.items()
                )
                profile_details = (
                    f"profile={_credential_profile}"
                    if _credential_profile is not None
                    else ""
                )
                details = ", ".join(
                    value for value in (profile_details, identity_details) if value
                )
                self._emit(
                    "Using cached AWS credentials"
                    + (f" ({details})" if details else "")
                )
                auth_successful = True
                break
            except ValueError:
                # No cached tokens - need to login
                if not email:
                    if not interactive:
                        raise RuntimeError(
                            "No cached AWS/Cognito credentials are available. "
                            "Pass email and password, or use interactive=True."
                        )
                    email = input("FrequenSol Email: ")
                if not password:
                    if not interactive:
                        raise RuntimeError(
                            "No cached AWS/Cognito credentials are available. "
                            "Pass email and password, or use interactive=True."
                        )
                    password = getpass.getpass("Password: ")

                self._emit(f"Authenticating as {email}...")
                auth.login(email, password)
                self._emit("AWS authentication successful")
                auth_successful = True
                break
            except ClientError as e:
                # Check if this is a ResourceNotFoundException (invalid cached config)
                if (
                    e.response["Error"]["Code"] == "ResourceNotFoundException"
                    and attempt == 0
                ):
                    logger.warning(
                        "⚠️  Cached configuration is outdated (AWS resources not found)"
                    )
                    self._emit("Refetching AWS configuration from domain")

                    # Refetch configuration (force refresh to bypass cache)
                    config_data = AWSSiteConfig._fetch_config_from_domain(
                        domain, force_refresh=True
                    )

                    # Cache the new configuration
                    AWSSiteConfig._cache_config(domain, config_data)

                    # Create new config instance
                    config = AWSSiteConfig(
                        user_pool_id=config_data["auth"]["userPoolId"],
                        client_id=config_data["auth"]["clientId"],
                        identity_pool_id=config_data["auth"]["identityPoolId"],
                        api_url=config_data["api"]["graphqlUrl"],
                        region=config_data["region"],
                        domain=domain,
                    )

                    # Reinitialize auth with new config
                    auth = CognitoAuth(
                        user_pool_id=config.user_pool_id,
                        client_id=config.client_id,
                        identity_pool_id=config.identity_pool_id,
                        region=config.region,
                        profile_name=_credential_profile,
                        domain=domain or config.domain,
                        expected_email=email,
                    )

                    # Leave the previous cache untouched until a successful login
                    # atomically replaces it. Binding validation rejects it below.
                    self._emit("Cloud credential binding changed; login is required")

                    # Continue to next iteration to try again with new config
                    continue
                else:
                    # Either not a ResourceNotFoundException or we already retried
                    raise

        if not auth_successful:
            raise RuntimeError(
                "Failed to authenticate after retrying with fresh configuration"
            )

        # Store auth for later use
        self.cognito_auth = auth

        # Get AWS credentials from Identity Pool
        credentials = self._get_aws_credentials_with_relogin(
            auth,
            email=email,
            password=password,
            interactive=interactive,
        )
        self.session = boto3.Session(
            aws_access_key_id=credentials["AccessKeyId"],
            aws_secret_access_key=credentials["SecretKey"],
            aws_session_token=credentials["SessionToken"],
            region_name=config.region,
        )

        # Initialize GraphQL client
        self.graphql_client = GraphQLClient(config.api_url, auth)

        # Fetch storage stack info from API to populate config
        # Storage is independent of the registered managed execution site.
        try:
            # Try to get storage stack info
            storage_info = self.graphql_client.get_storage_stack_info()
            config.s3_bucket = storage_info["bucketName"]
            self._emit(f"AWS storage stack loaded: bucket={config.s3_bucket}")
        except RuntimeError as e:
            error_msg = str(e).lower()
            # If storage stack doesn't exist, we'll create it on first sync
            if "no active storage stack" in error_msg:
                self._emit(
                    "AWS storage stack not found; it will be created on first sync."
                )
                # Don't set bucket yet - it will be set after stack creation in sync()
                config.s3_bucket = None
            else:
                logger.error(f"Failed to fetch storage stack info: {e}")
                raise RuntimeError(
                    f"Failed to fetch storage stack information: {e}\n"
                    f"Storage stack will be created automatically on first sync."
                ) from e
        except Exception as e:
            logger.error(f"Failed to fetch stack info: {e}")
            raise RuntimeError(f"Failed to fetch stack information: {e}") from e

        # A domain-config refresh replaces the dataclass instance, so reapply
        # the immutable named-profile selection before exposing it.
        config.partition = self.execution_profile.partition
        config.allow_unverified_compute = (
            self.execution_profile.allow_unverified_compute
        )
        config.cluster_id = self.execution_profile.cluster_id
        config.execution_resources = dict(self.execution_profile.execution_resources)
        self.config = config
        self.s3_client = self.session.client("s3", region_name=self.config.region)

    def _get_aws_credentials_with_relogin(
        self,
        auth,
        *,
        email: Optional[str],
        password: Optional[str],
        interactive: bool,
    ) -> Dict[str, str]:
        try:
            return auth.get_aws_credentials()
        except ValueError as exc:
            if not self._requires_cloud_relogin(exc):
                raise

            email, password = self._relogin_to_cloud(
                auth,
                email=email,
                password=password,
                interactive=interactive,
                reason=str(exc),
            )
            try:
                return auth.get_aws_credentials()
            except ValueError as retry_exc:
                credentials_path = getattr(auth, "credentials_path", "unknown")
                raise RuntimeError(
                    "FrequenSol cloud authentication failed after re-login. "
                    f"Credentials cache remains at: {credentials_path}. "
                    f"Original error: {retry_exc}"
                ) from retry_exc

    @staticmethod
    def _requires_cloud_relogin(error: ValueError) -> bool:
        message = str(error)
        return any(
            phrase in message
            for phrase in (
                "Please login again",
                "No refresh token found",
                "Refresh token expired",
            )
        )

    def _relogin_to_cloud(
        self,
        auth,
        *,
        email: Optional[str],
        password: Optional[str],
        interactive: bool,
        reason: str,
    ) -> tuple[str, str]:
        credentials_path = getattr(auth, "credentials_path", "unknown")
        if not email:
            if not interactive:
                raise RuntimeError(
                    self._cloud_relogin_required_message(
                        credentials_path=credentials_path,
                        reason=reason,
                    )
                )
            email = input("FrequenSol Email: ")
        if not password:
            if not interactive:
                raise RuntimeError(
                    self._cloud_relogin_required_message(
                        credentials_path=credentials_path,
                        reason=reason,
                    )
                )
            password = getpass.getpass("Password: ")

        self._emit("Cached FrequenSol cloud login expired; authenticating again")
        self._emit(f"Authenticating as {email}...")
        try:
            auth.login(email, password)
        except ValueError as exc:
            raise RuntimeError(
                "Cached FrequenSol cloud credentials could not be refreshed, "
                "and re-login did not complete. "
                f"Credentials cache remains at: {credentials_path}. "
                f"Login error: {exc}"
            ) from exc
        self._emit("AWS authentication successful")
        return email, password

    @staticmethod
    def _cloud_relogin_required_message(
        *, credentials_path: Union[str, Path], reason: str
    ) -> str:
        return (
            "Your cached FrequenSol cloud login expired. "
            f"Reason: {reason}\n"
            f"Credentials cache: {credentials_path}\n"
            "The credentials file was left unchanged and will be overwritten "
            "after a successful login.\n\n"
            "Re-run with interactive login enabled:\n"
            '  fs.Site(profile="cloud", interactive=True)\n\n'
            "Or pass credentials explicitly:\n"
            '  fs.Site(profile="cloud", email="you@example.com", password="...")'
        )

    def _refresh_s3_credentials(self) -> None:
        """Reload boto3 session and S3 client from the Identity Pool.

        Call when credentials may have expired (e.g. after a long simulation).
        No-op when not using Cognito authentication. Refreshed keys match what
        :meth:`_aws_cli_env` would pass to the AWS CLI.
        """
        if not hasattr(self, "cognito_auth") or self.cognito_auth is None:
            return
        credentials = self.cognito_auth.get_aws_credentials()
        self.session = boto3.Session(
            aws_access_key_id=credentials["AccessKeyId"],
            aws_secret_access_key=credentials["SecretKey"],
            aws_session_token=credentials["SessionToken"],
            region_name=self.config.region,
        )
        self.s3_client = self.session.client("s3", region_name=self.config.region)
        logger.debug("Refreshed AWS session and S3 client from Identity Pool")

    @staticmethod
    def _s3_error_requires_credential_refresh(error: ClientError) -> bool:
        """Return whether an S3 error can represent expired session credentials.

        S3 ``HeadObject`` responses do not include an error body, so botocore
        reports an expired or invalid session token as the generic code ``400``
        instead of ``ExpiredToken`` or ``InvalidToken``. Treat that one
        operation/code pair as refreshable; the caller still retries only once.
        """
        error_code = error.response.get("Error", {}).get("Code", "")
        return error_code in ("ExpiredToken", "InvalidToken") or (
            error_code == "400" and error.operation_name == "HeadObject"
        )

    @staticmethod
    def _upload_error_category(error: Exception) -> str:
        """Classify structured provider errors without exposing their payloads.

        boto3's managed uploader wraps ClientError in S3UploadFailedError.
        Inspect the bounded exception chain, never its private message text.
        """
        seen = set()
        current: Optional[BaseException] = error
        for _ in range(8):
            if current is None or id(current) in seen:
                break
            seen.add(id(current))
            if isinstance(current, ClientError):
                code = current.response.get("Error", {}).get("Code")
                if code in ("ExpiredToken", "InvalidToken"):
                    return "credentials_expired"
                if code in ("AccessDenied", "AccessDeniedException"):
                    return "storage_access_denied"
                return "upload_failed"
            current = current.__cause__ or current.__context__
        return "upload_failed"

    def _upload_file(self, local_path: Path, s3_key: str) -> None:
        """Retry only an expired upload once with this site's Cognito identity.

        Already staged files and submission mutations are never replayed. A
        non-Cognito site's own credential provider remains responsible for auth.
        """
        refreshed = False
        while True:
            refresh_needed = False
            try:
                self.s3_client.upload_file(
                    str(local_path), self.config.s3_bucket, s3_key
                )
                return
            except Exception as error:
                category = self._upload_error_category(error)
                refresh_needed = (
                    category == "credentials_expired"
                    and not refreshed
                    and getattr(self, "cognito_auth", None) is not None
                )
            # Leave the provider exception handler before refreshing or raising:
            # telemetry must not retain its private implicit exception context.
            if refresh_needed:
                refreshed = True
                try:
                    self._refresh_s3_credentials()
                except Exception:
                    category = "credential_refresh_failed"
                else:
                    continue
            raise RuntimeError(
                f"Cloud file upload failed ({category}). "
                "Check your storage access and retry."
            )

    def _aws_cli_env(self) -> Dict[str, str]:
        """Build a process environment so the AWS CLI uses Cognito Identity Pool credentials.

        Starts from a sanitized process environment, sets temporary AWS
        credentials and the region from this site's session, and clears AWS
        profile selection so the CLI does not fall back to shared credentials.
        """
        creds = self.session.get_credentials()
        if creds is None:
            raise RuntimeError(
                "No AWS credentials available for the AWS CLI. "
                "Re-authenticate with AWSSite (Cognito login)."
            )
        frozen = creds.get_frozen_credentials()
        env = build_subprocess_environment()
        env["AWS_ACCESS_KEY_ID"] = frozen.access_key
        env["AWS_SECRET_ACCESS_KEY"] = frozen.secret_key
        if frozen.token:
            env["AWS_SESSION_TOKEN"] = frozen.token
        else:
            env.pop("AWS_SESSION_TOKEN", None)
        env["AWS_DEFAULT_REGION"] = self.config.region
        env.pop("AWS_PROFILE", None)
        env.pop("AWS_DEFAULT_PROFILE", None)
        return env

    def _run_aws_cli(self, argv: List[str], **kwargs) -> subprocess.CompletedProcess:
        """Run an ``aws`` subprocess using Identity Pool credentials (not ~/.aws)."""
        run_kw = dict(kwargs)
        run_kw["env"] = self._aws_cli_env()
        return subprocess.run(argv, **run_kw)

    @property
    def work_dir(self) -> Path:
        """Get the S3 work directory as a Path-like object.

        Returns:
            Path object representing the S3 prefix.
        """
        # Return a Path object that represents the S3 prefix
        # This is used by project._transfer() to construct remote paths
        return Path(self.config.s3_prefix)

    @property
    def provisioned(self) -> bool:
        """Check if the site is provisioned.

        The service owns the registered managed Slurm site; SDK callers do not
        provision a cluster. Submission checks site availability on the server.
        """
        return True

    def fetch_vtk(self, job: BaseJob, path: Optional[Union[str, Path]] = None) -> None:
        """Fetch exact visualization and companion-data artifacts from S3."""
        job = self._result_job(job)

        self.fetch_artifacts(
            job,
            requests=(
                ArtifactRequest(role="visualization"),
                ArtifactRequest(role="visualization_data"),
                # Native solver v2 catalogs use format-specific roles.
                *(
                    ArtifactRequest(role=role)
                    for role in (
                        "vtk",
                        "vtu",
                        "vtr",
                        "vtp",
                        "vts",
                        "xmf",
                        "xdmf",
                        "acquisition_sources",
                        "acquisition_receivers",
                    )
                ),
            ),
            include_defaults=False,
            project_path=path,
        )

    def fetch_paraview(
        self, job: BaseJob, path: Optional[Union[str, Path]] = None
    ) -> None:
        """Fetch visualization files using the historical method name."""

        return self.fetch_vtk(job, path=path)

    def fetch_output_files(
        self,
        job: BaseJob,
        *,
        kind: Optional[str] = None,
        suffix: Optional[Union[str, tuple[str, ...]]] = None,
    ) -> Path:
        """Fetch supported filesystem-backed AWS outputs used by discovery."""

        job = self._result_job(job)

        paraview_kinds = {"vtk", "vtu", "vtr", "vtp", "vts", "xmf", "xdmf"}
        normalized_kind = str(kind).strip().lower() if kind is not None else None
        suffixes = (suffix,) if isinstance(suffix, str) else (suffix or ())
        paraview_suffixes = (".vtk", ".vtu", ".vtr", ".vtp", ".vts", ".xmf")
        suffix_can_match_paraview = not suffixes or any(
            not str(requested_suffix)
            or str(requested_suffix).lower().endswith(paraview_suffixes)
            for requested_suffix in suffixes
        )
        can_fetch_paraview = (
            normalized_kind in {None, *paraview_kinds} and suffix_can_match_paraview
        )

        if can_fetch_paraview and getattr(
            getattr(job, "outputs", None), "paraview", None
        ):
            self.fetch_paraview(job)
        return job._result_path

    def _validate_config(self):
        """Validate AWS configuration."""
        try:
            credentials = self._check_credentials()
            profile = self._check_profile()

            return {
                "credentials": credentials,
                "profile": profile,
                "s3_bucket": self.config.s3_bucket,
            }

        except Exception as e:
            raise RuntimeError(f"Failed to validate AWS configuration: {e}")

    def _check_credentials(self):
        """Check what AWS credentials are being used."""
        sts_client = self.session.client("sts")
        identity = sts_client.get_caller_identity()
        return {
            "account": identity["Account"],
            "user_id": identity["UserId"],
            "arn": identity["Arn"],
            "region": self.config.region,
        }

    def _check_profile(self):
        """Check what AWS profile is being used and list available profiles."""
        result = self._run_aws_cli(
            ["aws", "configure", "list-profiles"],
            capture_output=True,
            text=True,
            check=True,
        )
        return {
            "current_profile": self.session.profile_name,
            "available_profiles": result.stdout.strip().splitlines(),
        }

    def _test_aws_access(self):
        """Test basic AWS access to see if credentials are working."""
        identity = self.session.client("sts").get_caller_identity()
        buckets = self.s3_client.list_buckets()
        bucket_accessible = True
        bucket_error = None
        try:
            self.s3_client.head_bucket(Bucket=self.config.s3_bucket)
        except Exception as e:
            bucket_accessible = False
            bucket_error = str(e)
        return {
            "account": identity["Account"],
            "bucket_count": len(buckets["Buckets"]),
            "s3_bucket": self.config.s3_bucket,
            "bucket_accessible": bucket_accessible,
            "bucket_error": bucket_error,
        }

    def sync_s3(
        self, local_path: Union[str, Path], s3_key: Union[str, Path]
    ) -> Union[str, Path]:
        """Sync files/directories with S3 using boto3.

        Args:
            local_path: Local path to sync.
            s3_key: S3 key where data should be synced.

        Returns:
            S3 key where data was synced.

        Raises:
            RuntimeError: If sync fails.
        """
        local_path = Path(local_path)

        if not local_path.exists():
            raise FileNotFoundError(f"Path {local_path} does not exist")

        if local_path.is_file():
            self._upload_file(local_path, str(s3_key))
        else:
            for file_path in local_path.rglob("*"):
                if file_path.is_file():
                    relative_path = file_path.relative_to(local_path)
                    file_s3_key = f"{s3_key}/{relative_path}".replace("\\", "/")
                    self._upload_file(file_path, file_s3_key)
        return s3_key

    def _ensure_storage_bucket(self) -> None:
        """Load or create the authenticated user's Cloud storage bucket."""

        if self.graphql_client is not None:
            if (
                not self.config.s3_bucket
                or not self.graphql_client._check_storage_stack_exists()
            ):
                # Try to get existing storage stack first
                try:
                    storage_info = self.graphql_client.get_storage_stack_info()
                    self.config.s3_bucket = storage_info["bucketName"]
                    logger.debug(
                        f"Using existing storage stack: bucket={self.config.s3_bucket}"
                    )
                except RuntimeError:
                    # Storage stack doesn't exist, create it
                    logger.debug(
                        "Storage stack not found. Creating storage infrastructure..."
                    )
                    try:
                        # Deploy storage stack (userId extracted automatically from auth context)
                        deploy_result = self.graphql_client.deploy_storage_stack()

                        # Wait for stack to be ready (pass stackId so we wait for the one we just created)
                        logger.debug("Waiting for storage stack to be ready...")
                        expected_stack_id = deploy_result.get("stackId")
                        self.graphql_client.wait_for_storage_ready(
                            expected_stack_id=expected_stack_id
                        )

                        # Get storage stack info to update bucket name
                        storage_info = self.graphql_client.get_storage_stack_info()
                        self.config.s3_bucket = storage_info["bucketName"]
                        self._emit(
                            f"AWS storage stack ready: bucket={storage_info['bucketName']}"
                        )
                    except Exception as create_error:
                        raise RuntimeError(
                            f"Failed to create storage stack: {create_error}"
                        ) from create_error

    def sync(self, project):
        """Sync the project to S3.

        Automatically creates storage stack if it doesn't exist.

        Args:
            project: The Project to sync.

        Raises:
            RuntimeError: If sync fails or stack creation fails.
        """

        self._ensure_storage_bucket()

        self._emit(f"Syncing project '{project.name}' to S3")
        self._ensure_project_identity(
            project.path, getattr(project, "pretty_name", None) or project.name
        )
        project._transfer(self)
        self._emit(f"Project '{project.name}' synced to S3")

    def _sync_loaded_job_inputs(self, job: BaseJob, remote_project: str) -> None:
        """Stage simulation inputs when a loaded job has no live Project owner."""

        self._ensure_storage_bucket()
        local_simulation, remote_simulation = job.save_simulation_for_remote(
            self.__class__.__name__, remote_project
        )
        self.sync_s3(local_simulation, remote_simulation)
        self._emit(f"Synced simulation file to S3: {remote_simulation}")

        for local_file, remote_file in job.remote_input_files(remote_project):
            self.sync_s3(local_file, remote_file)
            self._emit(f"Synced simulation input to S3: {remote_file}")

    @staticmethod
    def _authored_project_metadata(
        job: BaseJob,
    ) -> tuple[Optional[str], Optional[str]]:
        """Recover authored project identity without treating a path as a name.

        Live jobs retain their owning ``Project``. Deserialized jobs intentionally
        do not, so recover metadata only from an unambiguous saved project file.
        Cloud can still derive its legacy storage key when no authored identity is
        available.
        """

        project_owner = getattr(job.simulation, "_project", None)
        project_name = getattr(project_owner, "name", None)
        if isinstance(project_name, str) and project_name.strip():
            project_display_name = getattr(project_owner, "pretty_name", None)
            if (
                not isinstance(project_display_name, str)
                or not project_display_name.strip()
            ):
                project_display_name = None
            return project_name.strip(), (
                project_display_name.strip() if project_display_name else None
            )

        project_path = getattr(job, "project_path", None)
        if project_path is None:
            return None, None

        try:
            project_files = sorted(Path(project_path).expanduser().glob("*.json"))
        except (OSError, TypeError, ValueError):
            return None, None
        if len(project_files) != 1:
            return None, None

        try:
            project_payload = json.loads(project_files[0].read_text())
        except (OSError, UnicodeError, json.JSONDecodeError):
            return None, None
        if not isinstance(project_payload, dict):
            return None, None
        project_name = project_payload.get("name")
        if (
            not isinstance(project_name, str)
            or not project_name.strip()
            or "version" not in project_payload
            or not isinstance(project_payload.get("simulations"), list)
        ):
            return None, None

        project_display_name = project_payload.get("pretty_name")
        if (
            not isinstance(project_display_name, str)
            or not project_display_name.strip()
        ):
            project_display_name = None
        return project_name.strip(), (
            project_display_name.strip() if project_display_name else None
        )

    def submit(self, job: BaseJob, **kwargs) -> RunHandle:
        """Submit a simulation job.

        Resolves the selected Cloud cluster and partition before preparing or reusing work.

        Submits through the authenticated GraphQL API.

        Args:
            job: The task to submit.
            **kwargs: Run options, including name and status email preferences.
                With ``accept_credit_quote=callback``, the callback receives the
                server quote before execution. Return True to accept its fingerprint.
                Pass ``check=True`` to make ``wait()`` raise by
                default for failed runs, or ``validate=False`` to skip SDK
                pre-run validation. Pass ``allow_cpu_sharing=True`` to allow up to
                two eligible single-CPU frequency jobs per vCPU; defaults to False.
                ``cluster_id``, ``partition`` and ``allow_unverified_compute``
                override site configuration defaults independently. Compatibility
                checks are best effort; allow_unverified_compute=True overrides
                incomplete or incorrect findings on an explicit partition.
                Standard usage charges apply even if compatibility issues cause failure.
                Access, enforced limits and execution protocols remain checked.
                Memory reservations remain unchanged. Pass ``retry=True`` with
                the authored job to reuse verified completed frequencies from the
                latest compatible terminal, settled Cloud run. Strict retries require unchanged
                scientific inputs, outputs, runtime version and execution topology.
                Resource budgets may change through the site configuration. A retry
                creates a new run; its ordinary rates and minimum charge apply only
                to newly performed work. ``force=True`` runs every frequency.

        Returns:
            Awaitable run handle.

        Raises:
            RuntimeError: If job submission fails.
        """
        if bool(kwargs.pop("postprocess_only", False)) or bool(
            getattr(job, "postprocess_only", False)
        ):
            raise NotImplementedError(
                "Managed Cloud execution cannot run a postprocess-only submission "
                f"({type(job).__name__}); run it on a local or HPC site"
            )
        if "sizing_policy" in kwargs:
            return self.submit_automatically(job, **kwargs)
        accept_quote = kwargs.pop("accept_credit_quote", None)
        if accept_quote is not None and not callable(accept_quote):
            raise ValueError("accept_credit_quote must be callable")
        unsupported = kwargs.keys() - {
            "cluster_id",
            "partition",
            "allow_unverified_compute",
            "name",
            "send_simulation_status_email",
            "allow_cpu_sharing",
            "force",
            "rerun",
            "skip",
            "skip_policy",
            "retry",
            "check",
            "validate",
            "fetch",
            "poll_interval",
        }
        if unsupported:
            raise ValueError(
                "Unsupported managed submission options: "
                + ", ".join(sorted(unsupported))
                + ". Select execution resources through a named site.toml profile."
            )
        allow_cpu_sharing = kwargs.pop("allow_cpu_sharing", False)
        if type(allow_cpu_sharing) is not bool:
            raise ValueError("allow_cpu_sharing must be a boolean")
        execution_arguments = self.execution_profile.graphql_arguments()
        from .execution_profile import resolve_compute_options

        execution_arguments = resolve_compute_options(execution_arguments, kwargs)
        for key in ("cluster_id", "partition", "allow_unverified_compute"):
            kwargs.pop(key, None)
        resources = execution_arguments["execution_resources"]
        if allow_cpu_sharing and (
            resources["nodes"] != 1 or resources["mpiRanks"] != 1
        ):
            raise ValueError("CPU sharing requires a single-node, single-rank profile")
        if allow_cpu_sharing:
            resources["allowCpuSharing"] = True
        fresh_run = bool(kwargs.pop("force", False) or kwargs.pop("rerun", False))
        skip_policy = SkipPolicy.from_value(
            kwargs.pop("skip", kwargs.pop("skip_policy", None))
        )
        fresh_run = bool(fresh_run or skip_policy.force)
        retry = kwargs.pop("retry", False)
        if type(retry) is not bool:
            raise ValueError("retry must be a boolean")
        if retry and fresh_run:
            raise ValueError("Choose retry=True or force=True, not both")
        check = bool(kwargs.pop("check", False))
        validate = kwargs.pop("validate", True)
        fetch = kwargs.pop("fetch", False)
        poll_interval = kwargs.pop("poll_interval", 10)
        if self.graphql_client is None:
            raise RuntimeError(
                "FrequenSolve Cloud requires Cognito authentication and the "
                "GraphQL API. Recreate this Site with a current Cloud profile."
            )
        # Resolve before any local reuse decision. The server revalidates at submit.
        resolved_compute = self.graphql_client.resolve_compute_cluster(
            cluster_id=execution_arguments.get("cluster_id"),
            execution_resources=execution_arguments.get("execution_resources"),
            partition=execution_arguments.get("partition"),
            allow_unverified_compute=execution_arguments.get(
                "allow_unverified_compute"
            ),
        )
        execution_arguments["expected_compute_identity"] = resolved_compute[
            "executionIdentity"
        ]
        self.prepare_job(job, validate=validate)
        reusable_execution = False
        if (
            not fresh_run
            and not retry
            and local_identity(job.project_path) is None
            and job._job_id
            and job.is_run_current()
        ):
            previous = self.graphql_client.get_simulation_status_details(
                str(job._job_id)
            )
            reusable_execution = (
                previous.get("executionSiteId") == resolved_compute["executionSiteId"]
                and previous.get("executionRegistrationFingerprint")
                == resolved_compute["executionIdentity"]
                and previous.get("computePlacement")
                == resolved_compute.get("computePlacement")
                and previous.get("status") in {"SUCCEEDED", "COMPLETED"}
            )
        if reusable_execution:
            job.write_run_state(status="skipped")
            self._emit(f"Skipping {job.name}; run is current")
            result_job = (
                self._snapshot_run_job(job, job._job_id) if job._job_id else job
            )
            handle = RunHandle.skipped(self, result_job)
            if fetch:
                handle._pending_fetch_fn = lambda run: self.fetch_outputs(run.job)
            return handle

        self.prepare_job(job, sync_project=True, validate=False)

        identity = self._ensure_project_identity(
            job.project_path,
            self._authored_project_metadata(job)[1]
            or self._authored_project_metadata(job)[0]
            or job.project_path.name,
        )
        project = self.project_storage_key(job.project_path)
        if getattr(job.simulation, "_project", None) is None:
            self._sync_loaded_job_inputs(job, project)

        try:
            # Validate result paths before staging or admitting remote work.
            self._prepare_run_snapshot(job)
            # Sync job file to S3
            local_job, remote_job = job.save_for_remote(
                self.__class__.__name__, project, include_job_id=False
            )
            s3_job_key = self.sync_s3(local_job, remote_job)
            self._emit(f"Synced job file to S3: {s3_job_key}")
            local_simulation, remote_simulation = job.save_simulation_for_remote(
                self.__class__.__name__, project
            )
            self.sync_s3(local_simulation, remote_simulation)

            # Check if using Cognito/GraphQL authentication
            self._emit(f"Submitting {job.name} via AWS GraphQL API")
            (
                authored_project_name,
                authored_project_display_name,
            ) = self._authored_project_metadata(job)

            # Freeze and validate the result layout before admitting remote work.
            run_job = self._prepare_run_snapshot(job)
            retry_arguments: dict[str, Any] = {"retry": True} if retry else {}
            project_identity_arguments: Dict[str, Any] = (
                {"project_id": identity.project_id} if identity else {}
            )
            submission_arguments: dict[str, Any] = dict(
                job_file_s3_key=str(s3_job_key),
                job_name=kwargs.get("name", f"frequensolve-{uuid.uuid4().hex[:8]}"),
                **project_identity_arguments,
                project_name=authored_project_name,
                project_display_name=authored_project_display_name,
                simulation_name=job.simulation.name,
                simulation_job_name=job.name,
                send_simulation_status_email=kwargs.get("send_simulation_status_email"),
                fresh=fresh_run,
                **retry_arguments,
                **execution_arguments,
            )
            if accept_quote is not None:
                preview = self.graphql_client.submit_job(
                    **submission_arguments, quote_only=True
                )
                quote = preview.get("creditQuote")
                fingerprint = (
                    quote.get("fingerprint") if isinstance(quote, dict) else None
                )
                if (
                    preview.get("status") != "CREDIT_QUOTE"
                    or not isinstance(fingerprint, str)
                    or not re.fullmatch(r"[0-9a-f]{64}", fingerprint)
                ):
                    raise ValueError("Cloud returned an invalid credit quote")
                if accept_quote(quote) is not True:
                    raise ValueError("Credit quote declined")
                submission_arguments["accepted_credit_quote_fingerprint"] = fingerprint
            result = self.graphql_client.submit_job(**submission_arguments)

            simulation_id = result["simulationId"]
            self._emit(
                f"AWS simulation submitted: id={simulation_id}, status={result['status']}"
            )

            job._job_id = simulation_id
            bound_job = self._bind_run_snapshot(run_job, simulation_id)
            job._cloud_result_binding = bound_job._cloud_result_binding
            return self._make_run_handle(
                bound_job,
                simulation_id,
                poll_interval=poll_interval,
                fetch=fetch,
                check=check,
                backend={
                    key: value
                    for key, value in {
                        "executionSiteId": result.get("executionSiteId")
                        or resolved_compute["executionSiteId"],
                        "executionRegistrationFingerprint": result.get(
                            "executionRegistrationFingerprint"
                        ),
                        "logicalAttemptId": result.get("logicalAttemptId")
                        or f"{simulation_id}:1",
                        "providerJobId": result.get("providerJobId"),
                        "executionState": normalize_execution_state(
                            result.get("executionState") or result.get("status")
                        ),
                        "requestedResources": execution_arguments.get(
                            "execution_resources"
                        ),
                    }.items()
                    if value is not None
                },
            )

        except Exception as e:
            raise RuntimeError(f"Failed to submit job: {e}")

    def handle(
        self, job: BaseJob, job_id: Optional[str] = None, mode: str = "attached"
    ) -> RunHandle:
        """Attach to an existing Cloud run with its own frozen result location."""
        selected_id = job_id or getattr(job, "_job_id", None)
        if selected_id is None:
            raise ValueError("Cannot create a run handle without a job id")
        run = self._make_run_handle(
            job,
            str(selected_id),
            poll_interval=getattr(getattr(self, "config", None), "poll_interval", 5),
        )
        run.mode = mode
        return run

    def _make_run_handle(
        self,
        job: BaseJob,
        job_id: str,
        poll_interval: float = 10,
        fetch: bool = False,
        check: bool = False,
        backend: Optional[Dict[str, Any]] = None,
    ) -> RunHandle:
        job = self._snapshot_run_job(job, str(job_id))
        return RunHandle(
            site=self,
            job=job,
            id=str(job_id),
            mode="aws",
            poll_interval=poll_interval,
            check=check,
            backend=backend or {"logicalAttemptId": f"{job_id}:1"},
            _logs_fn=lambda run, **options: self.fetch_logs(
                run.job, simulation_id=str(run.id), **options
            ),
            _status_fn=self._poll_run,
            _cancel_fn=lambda run: self.cancel_job(str(run.id)),
            _pending_fetch_fn=(
                (lambda run: self.fetch_outputs(run.job)) if fetch else None
            ),
        )

    @staticmethod
    def _output_relative_path(value: Union[str, Path]) -> str:
        text = str(value)
        path = PurePosixPath(text)
        if (
            path.is_absolute()
            or "\\" in text
            or any(part in {"", ".", ".."} for part in text.split("/"))
        ):
            raise ValueError("Cloud output paths must remain inside the run results")
        return path.as_posix()

    @staticmethod
    def _prepare_run_snapshot(job: _JobT) -> _JobT:
        """Freeze result interpretation and validate paths before remote submission."""
        if getattr(job, "_cloud_result_run_id", None) is not None:
            raise ValueError("Use the authored job to submit another Cloud run")
        authored = Path(job._result_path).resolve()
        authored.relative_to(Path(job.project_path).resolve())
        if callable(getattr(job, "load_images", None)):
            try:
                Path(job.save_path).resolve().relative_to(authored)
            except ValueError as exc:
                raise ValueError(
                    "Cloud imaging output path must be inside the job result directory"
                ) from exc
        outputs = getattr(job, "outputs", None)
        for output in [
            *(getattr(outputs, "paraview", None) or []),
            *(getattr(outputs, "wavefields", None) or []),
        ]:
            path = getattr(output, "path", None)
            if path is not None:
                AWSSite._output_relative_path(str(path))
        # Project ownership is navigation, not result interpretation. Avoid
        # copying every simulation in the project through this back-reference.
        project = getattr(job.simulation, "_project", None)
        memo = {id(project): project} if project is not None else {}
        # Subclasses carry result metadata too (for example imaging grids,
        # weights and regularization). Copy the complete job graph with one
        # memo so later authoring edits cannot alter an earlier run's reader.
        snapshot = deepcopy(job, memo)
        identity = local_identity(job.project_path)
        if identity:
            snapshot._cloud_project_prefix = identity.storage_prefix
        if hasattr(job, "_read_staged_provenance"):
            snapshot._frozen_staged_provenance = {
                "AWSSite": deepcopy(job._read_staged_provenance("AWSSite"))
            }
            staged = authored / "_fs_run" / "remote" / "AWSSite" / f"{job.name}.json"
            if staged.is_file() and not getattr(job, "_cloud_saved_plan_inputs", False):
                descriptor = staged.read_bytes()
                digest = "sha256:" + hashlib.sha256(descriptor).hexdigest()
                provenance = snapshot._frozen_staged_provenance["AWSSite"]
                if provenance.get("job", {}).get("digest") != digest:
                    raise RuntimeError(
                        "Cloud staged descriptor does not match its provenance; "
                        "prepare the job again before submitting"
                    )
                snapshot._cloud_staged_job_payload = json.loads(descriptor)
        return snapshot

    @staticmethod
    def _bind_run_snapshot(result: _JobT, simulation_id: str) -> _JobT:
        """Bind a private, prepared snapshot to the accepted run's output directory."""
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:@+-]{0,199}", simulation_id):
            raise ValueError(
                "Cloud results require a valid simulation id from submission"
            )
        authored = Path(result._result_path).resolve()
        payload = getattr(result, "_cloud_staged_job_payload", None)
        if payload is not None and not getattr(
            result, "_cloud_saved_plan_inputs", False
        ):
            result._cloud_authored_job_digest = result._frozen_staged_provenance[
                "AWSSite"
            ]["job"]["digest"]
            # Managed Slurm verifies the uploaded descriptor, then privately
            # scopes its output paths to the accepted run before invoking the
            # solver. Match those exact bytes, never a fingerprint supplied by
            # the remote result itself. Other staged fingerprints stay intact.
            project = Path(result.project_path).resolve()
            authored_relative = authored.relative_to(project).as_posix()

            def project_relative(value: str) -> str:
                return value.strip("/").removeprefix(
                    getattr(result, "_cloud_project_prefix", project.name) + "/"
                )

            if (
                project_relative(payload.get("result_path", "results"))
                != authored_relative
            ):
                raise ValueError(
                    "Cloud staged result path differs from the authored job"
                )
            scoped = deepcopy(payload)
            scoped["result_path"] = f"{authored_relative}/runs/{simulation_id}"
            for key in ("Image", "Imaging"):
                image = scoped.get(key)
                if isinstance(image, dict) and image.get("save_path"):
                    image_path = project_relative(image["save_path"])
                    if not image_path.startswith(authored_relative + "/"):
                        raise ValueError(
                            "Cloud staged imaging path escapes the job results"
                        )
                    image["save_path"] = (
                        scoped["result_path"]
                        + "/"
                        + image_path.removeprefix(authored_relative + "/")
                    )
            descriptor = (json.dumps(scoped, sort_keys=True) + "\n").encode()
            result._frozen_staged_provenance["AWSSite"]["job"] = {
                "digest": "sha256:" + hashlib.sha256(descriptor).hexdigest()
            }
        result._result_path_override = authored / "runs" / simulation_id
        result._job_id = simulation_id
        result._cloud_result_run_id = simulation_id
        result._cloud_result_binding = (simulation_id, result._result_path)
        if hasattr(result, "staged_artifact_fingerprints"):
            result._frozen_artifact_fingerprints = result.staged_artifact_fingerprints(
                "AWSSite"
            )
            result._frozen_task_fingerprints = getattr(
                result, "staged_task_fingerprints", result.staged_artifact_fingerprints
            )("AWSSite")
        if callable(getattr(result, "load_images", None)):
            relative = Path(result.save_path).resolve().relative_to(authored)
            result.save_path = result._result_path / relative
        return result

    @classmethod
    def _snapshot_run_job(cls, job: _JobT, simulation_id: str) -> _JobT:
        """Capture the submitted job's result layout without mutating its authoring state."""
        if getattr(job, "_cloud_result_run_id", None) == simulation_id:
            return job
        snapshot = cls._prepare_run_snapshot(job)
        # A restored legacy project can have a different directory name. Only
        # the original, digest-checked staged descriptor can suggest its key.
        # New submissions and immutable projects never use this recovery path.
        payload = getattr(snapshot, "_cloud_staged_job_payload", None)
        if payload and not hasattr(snapshot, "_cloud_project_prefix"):
            key, _, relative = payload.get("result_path", "").partition("/")
            if (
                key != Path(job.project_path).name
                and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,255}", key)
                and not key.startswith("pi_")
                and relative == f"jobs/{job.simulation.name}/{job.name}/results"
            ):
                name, _ = cls._authored_project_metadata(job)
                if name and snapshot.staged_artifact_fingerprints("AWSSite"):
                    snapshot._cloud_project_prefix = key
                    snapshot._cloud_legacy_project_name = name
        return cls._bind_run_snapshot(snapshot, simulation_id)

    def _result_job(self, job: _JobT) -> _JobT:
        """Resolve an owned run's frozen S3 location before downloading any artifacts."""
        simulation_id = getattr(job, "_job_id", None)
        if not isinstance(simulation_id, str):
            raise ValueError(
                "Cloud results require a valid simulation id from submission"
            )
        result = self._snapshot_run_job(job, simulation_id)
        cached = getattr(result, "_cloud_output_identity", None)
        legacy_name = getattr(result, "_cloud_legacy_project_name", None)
        if cached is not None and legacy_name is None:
            return result
        if self.graphql_client is None:
            raise RuntimeError("Authenticated GraphQL client is unavailable")
        project = Path(result.project_path).resolve()
        project_prefix = getattr(result, "_cloud_project_prefix", project.name)
        prefix = (
            f"{project_prefix}/{result._result_path.relative_to(project).as_posix()}/"
        )
        expected = f"s3://{self.config.s3_bucket}/{prefix}"
        if legacy_name is not None:
            if cached is not None:
                if (
                    cached != expected
                    or self.graphql_client.result_owner() != result._cloud_legacy_owner
                ):
                    raise RuntimeError(
                        "Cloud result location does not match the requested run"
                    )
                return result
            details = self.graphql_client.get_legacy_result_details(simulation_id)
            job_path = f"{project_prefix}/jobs/{result.simulation.name}/{result.name}"
            if (
                details.get("projectKey") != project_prefix
                or details.get("projectName") != legacy_name
                or details.get("simulationName") != result.simulation.name
                or details.get("jobName") != result.name
                or details.get("jobFileDataS3Key") != f"{job_path}/{result.name}.json"
                or details.get("resultPrefix") != prefix
            ):
                raise RuntimeError(
                    "Cloud result location does not match the requested run"
                )
        else:
            details = self.graphql_client.get_simulation_status_details(simulation_id)
        if (
            details.get("id") != simulation_id
            or details.get("outputIdentity") != expected
        ):
            raise RuntimeError(
                "Cloud result location does not match the requested run. "
                "Reopen the original saved project with its submission staging metadata."
            )
        strict_retry = details.get("strictRetryFingerprint")
        if strict_retry is not None:
            if not isinstance(strict_retry, str) or not re.fullmatch(
                r"[a-f0-9]{64}", strict_retry
            ):
                raise RuntimeError("Cloud returned an invalid strict-retry identity")
            authored_digest = getattr(result, "_cloud_authored_job_digest", None)
            if authored_digest is not None:
                # Strict-retry sites preserve the uploaded producer descriptor
                # even on a fresh run. Transport alone scopes its outputs. Use
                # our frozen staged digest, never a hash from remote artifacts.
                result._frozen_staged_provenance["AWSSite"]["job"] = {
                    "digest": authored_digest
                }
                result._frozen_artifact_fingerprints = (
                    result.staged_artifact_fingerprints("AWSSite")
                )
                result._frozen_task_fingerprints = result.staged_task_fingerprints(
                    "AWSSite"
                )
        if legacy_name is not None:
            result._cloud_legacy_owner = (details["accountId"], details["userId"])
        result._cloud_output_identity = expected
        return result

    def _poll_run(self, run: RunHandle) -> JobStatus:
        if self.graphql_client is None:
            raise RuntimeError("Authenticated GraphQL client is unavailable")
        status_details = self.graphql_client.get_simulation_status_details(str(run.id))
        for key in (
            "requestedResources",
            "allocatedResources",
            "executionSiteId",
            "executionRegistrationFingerprint",
            "logicalAttemptId",
            "providerJobId",
            "executionState",
            "failureReason",
            "creditSettlementMode",
            "creditSettlementStatus",
            "creditSettlementOperationId",
            "creditSettlementAmount",
        ):
            if status_details.get(key) is not None:
                run.backend[key] = status_details[key]
        raw_status = status_details["status"]
        raw = {**status_details, "source": "graphql"}
        message = str(status_details.get("failureMessage") or "")
        state = {
            "PENDING": "pending",
            "SUBMITTED": "pending",
            "RUNNING": "running",
            "SUCCEEDED": "completed",
            "COMPLETED": "completed",
            "FAILED": "failed",
            "CANCELED": "cancelled",
            "CANCELLED": "cancelled",
        }.get(str(raw_status).upper(), "unknown")
        return_code = (
            0
            if state == "completed"
            else (1 if state in {"failed", "cancelled"} else -1)
        )
        return JobStatus(
            state=state,
            return_code=return_code,
            job_id=str(run.id),
            message=message,
            raw=raw,
        )

    def fetch_traces(
        self,
        job: Union[BaseJob, List[BaseJob]],
        path: Optional[Union[str, Path]] = None,
        upscale: int = 1,
    ) -> Union[TraceDataset, Dict[str, TraceDataset]]:
        """Fetch exact durable trace artifacts from AWS storage.

        Args:
            job: A BaseJob object.
            path: The path to save the results to.
        """

        if isinstance(job, BaseJob):
            jobs = [job]
        else:
            jobs = job

        db_map = {}

        for job in jobs:
            job = self._result_job(job)
            try:
                self.fetch_artifacts(
                    job,
                    requests=(
                        ArtifactRequest(
                            role="simulated_traces",
                            representations=(
                                "hdf5_shard",
                                "packed_trace",
                                "packed_manifest",
                                "packed_hdf5",
                                "collection_manifest",
                            ),
                            retention="durable",
                        ),
                        ArtifactRequest(role="traces_metadata", retention="durable"),
                    ),
                    include_defaults=False,
                    project_path=path,
                    operations=("pack",),
                )
                project = Path(path).resolve() if path is not None else job.project_path
                db = (
                    job.traces.open(upscale=upscale, project_path=project)
                    if getattr(job, "workflow", None) == "transient"
                    else TraceDataset.from_job(job, upscale, project_path=project)
                )
                db_map[job.name] = db

            except Exception as e:
                logger.exception("Error downloading traces: %s", str(e))
                raise

        if len(db_map) == 1:
            return db_map[jobs[0].name]
        else:
            return db_map

    def fetch_wavefields(
        self,
        job: Union[BaseJob, List[BaseJob]],
        path: Optional[Union[str, Path]] = None,
        upscale: int = 1,
    ) -> Union[TraceDataset, Dict[str, TraceDataset]]:
        """Get wavefield results from AWS storage.

        Args:
            job: Single job or list of jobs to fetch.
            path: Optional local project root for downloaded artifacts.
            upscale: Optional upscaling factor for wavefield trace reads.

        Returns:
            Wavefield dataset for one job, or a mapping keyed by job name.
        """

        if isinstance(job, BaseJob):
            jobs = [job]
        else:
            jobs = job

        db_map = {}

        for item in jobs:
            item = self._result_job(item)
            try:
                if getattr(item, "workflow", None) == "transient":
                    if upscale != 1:
                        raise ValueError(
                            "Transient output uses native samples; upscale must be 1"
                        )
                    self.fetch_artifacts(
                        item,
                        requests=(ArtifactRequest(role="sampled_wavefield"),),
                        include_defaults=False,
                        project_path=path,
                        operations=("transient",),
                    )
                    db_map[item.name] = item.wavefields.open(project_path=path)
                    continue
                wavefield_outputs = item.wavefield_trace_outputs
                if not wavefield_outputs.groups:
                    raise ValueError("Job has no wavefield outputs")

                fetched = self.fetch_artifacts(
                    item,
                    requests=tuple(
                        ArtifactRequest(role=role)
                        for role in ("wavefield", "wavefields")
                    ),
                    include_defaults=False,
                    project_path=path,
                )
                if not fetched:
                    raise FileNotFoundError(
                        "No retained wavefield artifact was published for this job"
                    )

                db_map[item.name] = item.wavefields.open(
                    upscale=upscale,
                    project_path=(
                        Path(path).resolve() if path is not None else item.project_path
                    ),
                )

            except Exception as e:
                logger.exception("Error downloading wavefields: %s", str(e))
                raise

        if len(db_map) == 1:
            return db_map[jobs[0].name]
        return db_map

    def fetch_run_metadata(self, job: BaseJob) -> Optional[Path]:
        """Fetch and validate the authoritative result catalog."""
        job = self._result_job(job)
        self.fetch_artifact_catalog(job)
        return job._result_path / "_fs_run"

    def _solver_warnings(self, job: BaseJob) -> tuple[SolverWarning, ...]:
        """List the run's warning objects, fetch them, and read them locally."""

        prefix = self._s3_result_prefix(job)
        paginator = self.s3_client.get_paginator("list_objects_v2")
        listed: list[str] = []
        for directory in ("_fs_run/operations/", "_fs_run/tasks/"):
            for page in paginator.paginate(
                Bucket=self.config.s3_bucket, Prefix=f"{prefix}/{directory}"
            ):
                listed.extend(
                    str(item["Key"]).removeprefix(f"{prefix}/")
                    for item in page.get("Contents", [])
                )
        files = select_warning_files(listed)
        if not files:
            return ()
        with tempfile.TemporaryDirectory(prefix=".fs-warnings-") as temporary:
            stage = Path(temporary)
            self._download_s3_files(prefix, stage, files)
            return read_solver_warnings(stage)

    def fetch_image(self, job: Any) -> Any:
        """Fetch the committed ``image`` artifacts and open them.

        Args:
            job: :class:`~frequensolve.imaging.ImageKernelJob`.

        Returns:
            :class:`~frequensolve.imaging.ImageSet` for the job.
        """
        if not callable(getattr(job, "load_images", None)):
            raise TypeError(
                f"{type(job).__name__} has no images; expected an ImageKernelJob"
            )
        job = self._result_job(job)
        try:
            job.save_path.resolve().relative_to(job.project_path.resolve())
        except ValueError as exc:
            raise ValueError("Image output is outside project root") from exc
        self.fetch_artifacts(
            job,
            requests=(ArtifactRequest(role="image"),),
            include_defaults=False,
            operations=("smooth",),
        )
        return job.load_images()

    def fetch_outputs(
        self,
        job: BaseJob,
        *,
        requests: Sequence[ArtifactRequest] = (),
    ) -> Any:
        """Fetch durable final products, plus explicit auxiliary selectors."""
        job = self._result_job(job)

        requires_postprocess = getattr(job, "requires_postprocess", None)
        if callable(requires_postprocess) and requires_postprocess():
            return self.fetch_postprocess(job, requests=requests)

        # The packed trace manifest lives only in the pack operation result.
        self.fetch_artifacts(
            job, requests=requests, include_defaults=True, operations=("pack",)
        )
        if hasattr(job, "result_manifest_file"):
            return job.results
        traces = job.traces.open()
        if getattr(job.outputs, "wavefields", None):
            return {"traces": traces, "wavefields": job.wavefields.open()}
        return traces

    def fetch_logs(
        self,
        job: Union[BaseJob, List[BaseJob]],
        *,
        local_dir: Optional[Union[str, Path]] = None,
        task: Optional[int] = None,
        frequency: Optional[Union[float, complex]] = None,
        show: bool = False,
        simulation_id: Optional[str] = None,
    ) -> Union[Path, Dict[str, Path]]:
        """Download authenticated Slurm logs for one simulation per job.

        Task numbers are one-based. By default use the job's latest submission;
        run handles bind ``simulation_id`` to their own submission. Logs are
        staged before updating the local cache, with separate directories for
        each simulation so reruns cannot reuse an earlier run's cached logs.
        If the task archive is absent, retrieve the retained planner diagnostic;
        pass task/frequency to retrieve one task through the same authenticated
        API. Bounded paging preserves text and refuses incomplete/oversized logs.
        """
        if task is not None and frequency is not None:
            raise ValueError("Pass either `task` or `frequency`, not both")
        if task is not None and (
            isinstance(task, bool) or not isinstance(task, int) or task < 1
        ):
            raise ValueError("Log task numbers must be positive integers")
        jobs, single = self._as_jobs(job)
        if simulation_id is not None and not single:
            raise ValueError("An explicit simulation id requires a single job")
        requested_local_dir = Path(local_dir) if local_dir is not None else None
        result: Dict[str, Path] = {}
        for item in jobs:
            run_id = (
                simulation_id
                if simulation_id is not None
                else getattr(item, "_job_id", None)
            )
            if not isinstance(run_id, str) or not re.fullmatch(
                r"[A-Za-z0-9][A-Za-z0-9._:@+-]{0,199}", run_id
            ):
                raise ValueError(
                    "Cloud logs require a valid simulation id from submission"
                )
            selected_task = (
                self._frequency_task(item, frequency) if frequency is not None else task
            )
            remote = (
                f"s3://{self.config.s3_bucket}/{self.project_storage_key(item.project_path)}/jobs/"
                f"{item.simulation.name}/{item.name}/logs/{run_id}/"
            )
            if requested_local_dir is None:
                log_dir = Path(item._stdout_path) / run_id
            elif single:
                log_dir = requested_local_dir
            else:
                log_dir = requested_local_dir / item.name / run_id
            # Staging beside the destination keeps file replacement on one filesystem.
            log_dir.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(
                prefix=".slurm-logs-", dir=log_dir.parent
            ) as folder:
                staged = Path(folder)
                try:
                    if selected_task is None:
                        self.get(remote, staged)
                    else:
                        name = f"task_{selected_task}.log"
                        self.get(remote + name, staged / name)
                except FileNotFoundError:
                    self._fetch_api_logs(run_id, staged, task=selected_task)
                files = [
                    path
                    for path in staged.iterdir()
                    if path.is_file()
                    and (
                        path.name == "planner.log"
                        or re.fullmatch(r"task_[1-9][0-9]*\.log", path.name)
                    )
                ]
                if not files:
                    raise FileNotFoundError(
                        "Slurm logs are not available for this simulation yet"
                    )
                log_dir.mkdir(parents=True, exist_ok=True)
                names = {path.name for path in files}
                for path in files:
                    path.replace(log_dir / path.name)
                if selected_task is None:
                    for stale in [
                        *log_dir.glob("task_*.log"),
                        *log_dir.glob("planner.log"),
                    ]:
                        if stale.name not in names:
                            stale.unlink()
            selected = (
                log_dir / f"task_{selected_task}.log"
                if selected_task is not None
                else log_dir
            )
            if show:
                planner_only = selected_task is None and names == {"planner.log"}
                self._show_logs(
                    log_dir / "planner.log" if planner_only else selected,
                    job_name=item.name,
                    label="planner log" if planner_only else "log",
                )
            result[item.name] = selected
        return result[jobs[0].name] if single else result

    def test_api_connectivity(self) -> bool:
        """Verify the authenticated GraphQL API is reachable.

        Returns:
            True if API is accessible, False otherwise.
        """
        if self.graphql_client is None:
            return False
        try:
            return (
                self.graphql_client.execute(
                    "query CloudConnectivity { __typename }"
                ).get("__typename")
                == "Query"
            )
        except Exception as exc:
            logger.warning("GraphQL connectivity probe failed: %s", exc)
            return False

    def cancel_job(self, job_id: str) -> None:
        """Cancel a running simulation.

        Args:
            job_id: The simulation ID to cancel.

        Raises:
            RuntimeError: If cancellation fails or simulation cannot be cancelled.
        """
        if self.graphql_client is None:
            raise RuntimeError(
                "GraphQL client not available. Cannot cancel simulation. "
                "This method requires Cognito authentication."
            )

        # Check simulation status
        try:
            status = self.graphql_client.get_simulation_status(job_id)
        except RuntimeError:
            raise RuntimeError(
                "Could not check the Cloud simulation status before cancellation; "
                "check Cloud access and configuration before retrying"
            ) from None

        # Check if simulation is in a cancellable state
        terminal_states = {"SUCCEEDED", "COMPLETED", "FAILED", "CANCELED", "CANCELLED"}
        if str(status).upper() in terminal_states:
            logger.warning(
                f"Simulation {job_id} is already in terminal state: {status}. "
                "Nothing to cancel."
            )
            return

        try:
            self.graphql_client.cancel_simulation(job_id)
        except RuntimeError:
            # Completion can win the race with cancellation. Reconcile once,
            # without repeating a mutation whose outcome may be uncertain.
            try:
                current_status = self.graphql_client.get_simulation_status(job_id)
            except RuntimeError:
                current_status = None
            if str(current_status).upper() in terminal_states:
                return
            raise

    def put(
        self,
        local_path: Union[str, Path],
        remote_path: Union[str, Path],
    ):
        """Transfer files from local path to S3.

        Args:
            local_path: Local path to transfer from
            remote_path: S3 key path (relative to work_dir) to transfer to
        """
        local_path = Path(local_path)
        remote_path = Path(remote_path)

        if not local_path.exists():
            raise FileNotFoundError("Local upload path does not exist")

        # Construct full S3 key by combining work_dir (s3_prefix) with remote_path
        s3_key = str(self.work_dir / remote_path).replace("\\", "/")

        logger.debug("Uploading files to Cloud storage")

        if local_path.is_file():
            self._upload_file(local_path, s3_key)
        else:
            for file_path in local_path.rglob("*"):
                if file_path.is_file():
                    relative_path = file_path.relative_to(local_path)
                    file_s3_key = f"{s3_key}/{relative_path}".replace("\\", "/")
                    self._upload_file(file_path, file_s3_key)

    def get(
        self,
        s3_path: Union[str, Path],
        local_path: Union[str, Path],
        overwrite: bool = False,
    ):
        """Transfer files from S3 path to local path using boto3.

        Uses the site's Cognito-backed S3 client so Identity Pool temporary
        credentials apply (same principal as :meth:`_run_aws_cli`). Refreshes
        credentials on expiry (e.g. after a long simulation wait; typical
        lifetime ~1 hour).

        Args:
            s3_path: S3 path to transfer from (e.g., 's3://bucket/key' or 's3://bucket/key/')
            local_path: Local path to transfer to
            overwrite: Overwrite existing files (not used; always overwrites)
        """
        logger.debug("Attempting an AWS S3 result transfer")

        local_path = Path(local_path)
        s3_path_str = str(s3_path)

        def _do_get() -> None:
            # Parse s3://bucket/key/ format
            if not s3_path_str.startswith("s3://"):
                raise ValueError(f"Invalid S3 path: {s3_path_str}")
            path_parts = s3_path_str[5:].split("/", 1)  # Remove 's3://'
            bucket = path_parts[0]
            key = path_parts[1] if len(path_parts) > 1 else ""

            def _local_target(relative_key: str) -> Path:
                relative = PurePosixPath(relative_key)
                if (
                    not relative_key
                    or relative.is_absolute()
                    or "\\" in relative_key
                    or any(part in {"", ".", ".."} for part in relative.parts)
                ):
                    raise RuntimeError(
                        "Cloud storage returned an unsafe result object path"
                    )
                root = local_path.resolve(strict=False)
                candidate = local_path.joinpath(*relative.parts).resolve(strict=False)
                try:
                    candidate.relative_to(root)
                except ValueError:
                    raise RuntimeError(
                        "Cloud storage returned an unsafe result object path"
                    ) from None
                return candidate

            def _download_object(object_key: str) -> int:
                if local_path.exists() and local_path.is_dir():
                    local_file = _local_target(PurePosixPath(object_key).name)
                elif local_path.exists():
                    local_file = local_path
                elif local_path.suffix:
                    local_file = local_path
                else:
                    local_file = _local_target(PurePosixPath(object_key).name)
                local_file.parent.mkdir(parents=True, exist_ok=True)
                self.s3_client.download_file(bucket, object_key, str(local_file))
                return 1

            def _missing_object(error: ClientError) -> bool:
                error_code = error.response.get("Error", {}).get("Code", "")
                return error_code in ("404", "NoSuchKey", "NotFound")

            if key and not s3_path_str.endswith("/"):
                try:
                    self.s3_client.head_object(Bucket=bucket, Key=key)
                except ClientError as e:
                    if not _missing_object(e):
                        raise
                else:
                    downloaded = _download_object(key)
                    logger.debug(
                        "Transfer completed successfully (%d files)", downloaded
                    )
                    return

            prefix = key.rstrip("/") + "/" if key else ""

            # Create local directory
            local_path.mkdir(parents=True, exist_ok=True)

            # List and download objects using Cognito-backed s3_client
            paginator = self.s3_client.get_paginator("list_objects_v2")
            downloaded = 0
            for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
                for obj in page.get("Contents", []):
                    key = obj["Key"]
                    if key.endswith("/"):
                        continue
                    # Preserve relative path under prefix
                    rel_key = key[len(prefix) :] if prefix else key
                    local_file = _local_target(rel_key)
                    local_file.parent.mkdir(parents=True, exist_ok=True)
                    self.s3_client.download_file(bucket, key, str(local_file))
                    downloaded += 1

            if downloaded == 0:
                raise FileNotFoundError(
                    "No S3 objects matched the requested Cloud result path"
                )
            logger.debug("Transfer completed successfully (%d files)", downloaded)

        refreshed = False
        while True:
            try:
                _do_get()
                return
            except ClientError as exc:
                if (
                    self._s3_error_requires_credential_refresh(exc)
                    and not refreshed
                    and hasattr(self, "cognito_auth")
                ):
                    logger.info("Credentials expired, refreshing from Identity Pool...")
                    self._refresh_s3_credentials()
                    refreshed = True
                    continue
                error_code = exc.response.get("Error", {}).get("Code", "unknown")
                logger.error("S3 transfer failed (AWS error code %s)", error_code)
                raise RuntimeError(
                    f"S3 transfer failed (AWS error code {error_code})"
                ) from None
            except FileNotFoundError:
                raise
            except Exception as exc:
                logger.error("S3 transfer failed (%s)", type(exc).__name__)
                raise RuntimeError(
                    f"S3 transfer failed ({type(exc).__name__})"
                ) from None

    # if __name__ == "__main__":
    #     # Example usage
    #     config = AWSSiteConfig.from_domain('app.frequensol.com')
    #     site = AWSSite(domain='app.frequensol.com')

    @staticmethod
    def _exact_s3_paths(values: Iterable[Union[str, Path]]) -> tuple[str, ...]:
        """Validate and deduplicate portable result-relative object paths."""

        result = []
        seen = set()
        for value in values:
            raw = str(value)
            path = PurePosixPath(raw)
            if (
                not raw
                or "\\" in raw
                or "\0" in raw
                or re.match(r"^[A-Za-z]:", raw)
                or path.is_absolute()
                or "." in path.parts
                or ".." in path.parts
                or path.as_posix() != raw
            ):
                raise ValueError("S3 artifact paths must be normalized relative paths")
            if raw not in seen:
                seen.add(raw)
                result.append(raw)
        return tuple(result)

    def _s3_result_prefix(self, job: BaseJob) -> str:
        """Return the exact object prefix containing one job's result tree."""

        job = self._result_job(job)
        return job._cloud_output_identity.removeprefix(
            f"s3://{self.config.s3_bucket}/"
        ).rstrip("/")

    @staticmethod
    def _local_result_path(
        job: BaseJob,
        project_path: Optional[Union[str, Path]] = None,
    ) -> Path:
        """Map a job result directory beneath an optional relocated project."""

        if project_path is None:
            return job._result_path
        relative = job._result_path.resolve().relative_to(
            Path(job.project_path).resolve()
        )
        return Path(project_path).resolve() / relative

    def _download_s3_files(
        self,
        prefix: str,
        local_root: Path,
        relative_paths: Iterable[Union[str, Path]],
        *,
        missing_ok: bool = False,
    ) -> list[Path]:
        """Download only explicit S3 keys; never list an object prefix."""

        paths = self._exact_s3_paths(relative_paths)
        local_root.mkdir(parents=True, exist_ok=True)
        fetched = []
        for relative in paths:
            key = f"{prefix.rstrip('/')}/{relative}"
            local = local_root / Path(*PurePosixPath(relative).parts)

            def download() -> None:
                with atomic_output_path(local) as temporary:
                    self.s3_client.download_file(
                        self.config.s3_bucket,
                        key,
                        str(temporary),
                    )

            downloaded = False
            for attempt in range(2):
                try:
                    download()
                    downloaded = True
                    break
                except ClientError as exc:
                    code = str(exc.response.get("Error", {}).get("Code", ""))
                    if (
                        attempt == 0
                        and self._s3_error_requires_credential_refresh(exc)
                        and hasattr(self, "cognito_auth")
                    ):
                        self._refresh_s3_credentials()
                        continue
                    if code in {"404", "NoSuchKey", "NotFound"}:
                        if missing_ok:
                            break
                        raise FileNotFoundError(
                            f"S3 artifact is missing: {key}"
                        ) from exc
                    raise
            if not downloaded:
                continue
            fetched.append(local)
        return fetched

    def fetch_artifact_catalog(
        self,
        job: BaseJob,
        *,
        project_path: Optional[Union[str, Path]] = None,
        operations: Sequence[str] = (),
    ) -> Union[TaskIndex, ArtifactCatalog, CombinedArtifactCatalog]:
        """Fetch authoritative task metadata and named operation results."""
        job = self._result_job(job)

        modal = getattr(job, "n_modes", None) is not None
        transient = getattr(job, "workflow", None) == "transient" and not modal
        tasks = () if transient else tuple(range(1, job.n_tasks + 1))
        if modal:
            operations = tuple(
                operation for operation in operations if operation != "transient"
            )
        if transient:
            operations = (*operations, "transient")
        requested_operations = tuple(dict.fromkeys(operations))
        local_root = self._local_result_path(job, project_path)
        prefix = self._s3_result_prefix(job)
        local_root.parent.mkdir(parents=True, exist_ok=True)
        if job.staged_artifact_fingerprints(self.__class__.__name__) is None:
            raise RuntimeError(
                "Remote staged provenance is missing; restage the job before fetching"
            )
        index_path = "_fs_run/tasks.h5"
        result_paths = tuple(
            f"_fs_run/tasks/task_{task:06d}/result.json" for task in tasks
        )
        operation_paths = {
            operation: operation_result_path(Path(), operation).as_posix()
            for operation in requested_operations
        }
        with tempfile.TemporaryDirectory(
            prefix=".fs-catalog-", dir=local_root.parent
        ) as temporary:
            stage = Path(temporary)
            use_index = False
            if tasks:
                self._download_s3_files(
                    prefix,
                    stage,
                    (index_path,),
                    missing_ok=True,
                )
                try:
                    catalog: Union[TaskIndex, ArtifactCatalog] = TaskIndex.read(stage)
                    self._validate_remote_catalog(job, catalog, tasks)
                    use_index = True
                except (ArtifactContractError, OSError, RuntimeError):
                    self._download_s3_files(
                        prefix,
                        stage,
                        result_paths,
                        missing_ok=True,
                    )
                    catalog = ArtifactCatalog.read_task_results(stage, tasks=tasks)
                    self._validate_remote_catalog(job, catalog, tasks)

            if operation_paths:
                self._download_s3_files(
                    prefix,
                    stage,
                    tuple(operation_paths.values()),
                    missing_ok=True,
                )
            operation_results = {}
            for operation, relative in operation_paths.items():
                path = stage / relative
                if not path.is_file():
                    continue
                result = OperationResult.read(
                    path,
                    result_path=stage,
                    workflow=operation,
                )
                self._validate_remote_operation(job, result)
                operation_results[operation] = result

            candidates = (index_path,) if use_index else result_paths
            publish = [path for path in candidates if (stage / path).is_file()]
            publish.extend(
                relative
                for operation, relative in operation_paths.items()
                if operation in operation_results
            )
            for relative in publish:
                target = local_root / relative
                with atomic_output_path(target) as temporary_path:
                    shutil.copyfile(stage / relative, temporary_path)
            if not use_index:
                (local_root / index_path).unlink(missing_ok=True)
            for operation, relative in operation_paths.items():
                if operation not in operation_results:
                    (local_root / relative).unlink(missing_ok=True)

        task_catalog = (
            TaskIndex.read(local_root)
            if use_index
            else ArtifactCatalog.read_task_results(local_root, tasks=tasks)
        )
        if not requested_operations:
            return task_catalog
        return CombinedArtifactCatalog(
            result_path=local_root.resolve(strict=False),
            task_catalog=task_catalog,
            operations={
                operation: OperationResult.read(
                    local_root / relative,
                    result_path=local_root,
                    workflow=operation,
                )
                for operation, relative in operation_paths.items()
                if (local_root / relative).is_file()
            },
        )

    def _validate_remote_catalog(
        self,
        job: BaseJob,
        catalog: Union[TaskIndex, ArtifactCatalog],
        tasks: Sequence[int],
    ) -> None:
        """Require exact task partitions and current staged provenance."""

        validate_remote_task_catalog(
            job, catalog, tasks, site_name=self.__class__.__name__
        )

    def _validate_remote_operation(self, job: BaseJob, result: OperationResult) -> None:
        """Require a successful operation from the current staged generation."""

        fingerprints = job.staged_artifact_fingerprints(self.__class__.__name__)
        if (
            fingerprints is None
            or not result.successful
            or any(
                result.fingerprints.get(key) != value
                for key, value in fingerprints.items()
            )
        ):
            raise RuntimeError(
                f"Remote operation {result.name!r} does not match the current "
                "staged job"
            )

    def fetch_artifacts(
        self,
        job: BaseJob,
        *,
        requests: Sequence[ArtifactRequest] = (),
        include_defaults: bool = True,
        project_path: Optional[Union[str, Path]] = None,
        operations: Sequence[str] = (),
    ) -> list[Path]:
        """Fetch exact catalog-selected S3 objects and collection parts."""
        job = self._result_job(job)

        local_root = self._local_result_path(job, project_path)
        prefix = self._s3_result_prefix(job)
        catalog = (
            self.fetch_artifact_catalog(
                job,
                project_path=project_path,
                operations=operations,
            )
            if operations
            else self.fetch_artifact_catalog(job, project_path=project_path)
        )
        return fetch_artifact_payloads(
            catalog,
            fetch_files=lambda paths: self._download_s3_files(
                prefix,
                local_root,
                paths,
            ),
            requests=requests,
            include_defaults=include_defaults,
        )

    def fetch_postprocess(
        self,
        job: BaseJob,
        *,
        requests: Sequence[ArtifactRequest] = (),
    ) -> list[Path]:
        """Fetch required control products through their operation catalog."""
        job = self._result_job(job)

        fetched = self.fetch_artifacts(
            job,
            requests=(
                *(ArtifactRequest(role=role) for role in POSTPROCESS_ARTIFACT_ROLES),
                *requests,
            ),
            include_defaults=False,
            operations=("smooth",),
        )
        if not fetched:
            raise FileNotFoundError("No postprocess artifact was published")
        return fetched

    def _fetch_api_logs(
        self,
        simulation_id: str,
        log_dir: Path,
        *,
        task: Optional[int],
    ) -> None:
        """Read retained planner logs, or one selected task, through Cloud's API."""
        if self.graphql_client is None:
            raise FileNotFoundError(
                "Cloud logs are unavailable from storage or the Cloud API"
            )
        chunks: list[str] = []
        cursor: Optional[str] = None
        size = 0
        for _ in range(16):
            page = self.graphql_client.get_simulation_logs(
                simulation_id,
                frequency_index=task - 1 if task is not None else None,
                before_byte=cursor,
            )
            if (
                not isinstance(page, dict)
                or type(page.get("available")) is not bool
                or type(page.get("truncated")) is not bool
                or not isinstance(page.get("logs"), list)
            ):
                raise RuntimeError("Cloud returned an invalid simulation log page")
            if not page["available"]:
                if cursor is not None or page["logs"] or page["truncated"]:
                    raise RuntimeError("Cloud log changed during retrieval")
                raise FileNotFoundError(
                    "No retained Cloud planner/task log is available for this run"
                )
            events = page["logs"]
            if any(
                not isinstance(event, dict)
                or not isinstance(event.get("message"), str)
                or not isinstance(event.get("timestamp"), str)
                for event in events
            ):
                raise RuntimeError("Cloud returned invalid simulation log events")
            text = "".join(event["message"] for event in events)
            size += len(text.encode("utf-8"))
            if size > 1024 * 1024:
                raise RuntimeError(
                    "Cloud log exceeds the SDK retrieval limit; use the product log panel"
                )
            chunks.append(text)
            next_cursor = page.get("nextToken")
            if not page["truncated"]:
                if next_cursor is not None:
                    raise RuntimeError("Cloud returned an inconsistent log cursor")
                break
            if (
                not text
                or not isinstance(next_cursor, str)
                or not re.fullmatch(r"[1-9][0-9]{0,15}", next_cursor)
                or int(next_cursor) > 2**53 - 1
                or (cursor is not None and int(next_cursor) >= int(cursor))
            ):
                raise RuntimeError("Cloud returned an invalid or repeated log cursor")
            cursor = next_cursor
        else:
            raise RuntimeError(
                "Cloud log exceeds the SDK page limit; use the product log panel"
            )
        text = "".join(reversed(chunks))
        if not text:
            raise FileNotFoundError(
                "The retained Cloud planner/task log is currently empty"
            )
        name = f"task_{task}.log" if task is not None else "planner.log"
        (log_dir / name).write_text(text, encoding="utf-8")

    def get_job_status_from_api(self, job_id: str) -> Dict[str, Any]:
        """Return cloud job status through the authenticated GraphQL client.

        This compatibility method preserves the former public entry point while
        the cloud transport moves from REST to GraphQL.
        """

        warnings.warn(
            "AWSSite.get_job_status_from_api() is deprecated; use RunHandle status APIs",
            DeprecationWarning,
            stacklevel=2,
        )
        if self.graphql_client is None:
            return {}
        try:
            details_getter = getattr(
                self.graphql_client, "get_simulation_status_details", None
            )
            if callable(details_getter):
                return dict(details_getter(job_id))
            return {"status": self.graphql_client.get_simulation_status(job_id)}
        except Exception as exc:
            logger.warning(
                "GraphQL status lookup failed (%s)",
                type(exc).__name__,
            )
            return {}

"""Billing guard: turn billing off for the project as soon as it costs anything.

A Cloud Billing budget publishes the project's spend to a Pub/Sub topic several times a day. This
function receives each update and, once the cost reaches STOP_AT (default 0.01, in the budget's
currency), it:

1. removes public access from the Cloud Run service, which takes effect within seconds: requests are
   refused, so no instance runs and nothing more is billed for it;
2. unlinks the billing account from the project, which stops every paid service in it (Google shuts
   resources down over the following minutes) and makes further charges impossible.

To turn the service back on, see docs/hosting.md ("Billing guard").

Settings (environment variables):
  PROJECT_ID  the project to protect
  SERVICE     the Cloud Run service to take offline, as projects/P/locations/R/services/S
  STOP_AT     cost at which billing is turned off (default 0.01)
  SIMULATE    "true" to only log what would happen (for testing)
"""

from __future__ import annotations

import base64
import json
import os

import functions_framework
from google.cloud import billing_v1, run_v2


def _take_offline(service: str) -> None:
    """Remove allUsers from the service's invoker role: public requests get 403 from now on."""
    client = run_v2.ServicesClient()
    policy = client.get_iam_policy(request={"resource": service})
    changed = False
    for binding in policy.bindings:
        if binding.role == "roles/run.invoker" and "allUsers" in binding.members:
            binding.members.remove("allUsers")
            changed = True
    if changed:
        client.set_iam_policy(request={"resource": service, "policy": policy})
        print(f"Public access removed from {service}.")


def _should_stop(update: dict, stop_at: float) -> bool:
    return float(update.get("costAmount", 0)) >= stop_at


@functions_framework.cloud_event
def guard(event) -> None:
    update = json.loads(base64.b64decode(event.data["message"]["data"]).decode())
    project = os.environ["PROJECT_ID"]
    stop_at = float(os.environ.get("STOP_AT", "0.01"))
    cost = float(update.get("costAmount", 0))
    print(f"Budget update for {project}: cost {cost} {update.get('currencyCode', '')} (stop at {stop_at})")
    if not _should_stop(update, stop_at):
        return

    name = f"projects/{project}"
    service = os.environ.get("SERVICE")
    if os.environ.get("SIMULATE", "").lower() == "true":
        print(f"SIMULATE: would take {service} offline and turn billing off for {project} now.")
        return
    if service:
        try:
            _take_offline(service)
        except Exception as exc:  # noqa: BLE001 — cutting billing below must still happen
            print(f"Could not remove public access from {service}: {exc!r}")
    # Unlinking billing that is already off is a no-op, so this needs no "is it on?" check (or the permission for it).
    client = billing_v1.CloudBillingClient()
    client.update_project_billing_info(
        name=name, project_billing_info=billing_v1.ProjectBillingInfo(billing_account_name="")
    )
    print(f"Billing turned OFF for {project}: cost {cost} reached {stop_at}.")

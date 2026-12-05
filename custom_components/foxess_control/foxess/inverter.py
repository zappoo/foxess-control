"""High-level inverter control: work modes and battery state."""

from __future__ import annotations

import datetime
import logging
from typing import TYPE_CHECKING, Any

from ..smart_battery.events import SCHEDULE_WRITE, emit_event
from ..smart_battery.types import MinSocSettings, ScheduleGroup, WorkMode

if TYPE_CHECKING:
    from .client import FoxESSClient

__all__ = ["Inverter", "MinSocSettings", "ScheduleGroup", "WorkMode"]

_LOGGER = logging.getLogger(__name__)

_SCHEDULE_ENDPOINT = "/op/v0/device/scheduler/enable"
_PLANT_LIST = "/op/v0/plant/list"
_DEVICE_LIST = "/op/v0/device/list"
_DEVICE_DETAIL = "/op/v0/device/detail"
_PLANT_DETAIL = "/op/v0/plant/detail"
_PAGE_SIZE = 10
_MAX_PAGES = 50
_STATION_KEYS = ("stationID", "stationId", "plantId", "plantID")


def _parse_real_time(result: Any) -> dict[str, Any]:
    """Extract variable->value map from the real-time query response.

    The API returns [{datas: [{variable, value, ...}, ...], deviceSN, time}].
    """
    if isinstance(result, list) and result:
        first = result[0]
        if isinstance(first, dict) and "datas" in first:
            return {d["variable"]: d["value"] for d in first["datas"]}
        if isinstance(first, dict) and "variable" in first:
            return {d["variable"]: d["value"] for d in result}
    return {}


def active_work_mode(
    groups: list[dict[str, Any]], now: datetime.datetime
) -> WorkMode | None:
    """Return the enabled schedule group's mode at *now*.

    No API call. A window that contains the current minute wins, including
    windows that wrap midnight. When no enabled group covers *now* the
    inverter is in self-use, which this returns as ``None``.
    """
    cur_minutes = now.hour * 60 + now.minute
    for group in groups:
        if group.get("enable") != 1:
            continue
        start = group.get("startHour", 0) * 60 + group.get("startMinute", 0)
        end = group.get("endHour", 0) * 60 + group.get("endMinute", 0)
        covers = start <= cur_minutes < end or (
            start > end and (cur_minutes >= start or cur_minutes < end)
        )
        if not covers:
            continue
        try:
            return WorkMode(group.get("workMode", ""))
        except ValueError:
            return None
    return None


def _dict_rows(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, dict)]


def _page_rows(result: Any) -> tuple[list[dict[str, Any]], int | None]:
    """Return ``(rows, total)`` from a paginated Open API result."""
    if not isinstance(result, dict):
        return [], None
    total = result.get("total")
    return _dict_rows(result.get("data")), total if isinstance(total, int) else None


def _serial_equal(candidate: object, serial: str) -> bool:
    return (
        isinstance(candidate, str)
        and candidate.strip().upper() == serial.strip().upper()
    )


def _station_id(record: dict[str, Any]) -> str | None:
    """Read a plant id from a device or plant record."""
    for key in _STATION_KEYS:
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
        if isinstance(value, int) and not isinstance(value, bool):
            return str(value)
    return None


class Inverter:
    """Manage a single FoxESS inverter."""

    # Multiplier applied to the inverter's rated capacity (kW) to derive
    # the fdPwr value in watts.  The FoxESS app uses capacity * 1050.
    CAPACITY_TO_FD_PWR = 1050

    def __init__(self, client: FoxESSClient, serial_number: str) -> None:
        self.client = client
        self.sn = serial_number
        self._max_power_w: int | None = None
        self._device_type: str | None = None
        self._schedule_cache: dict[str, Any] | None = None

    @property
    def max_power_w(self) -> int:
        """Inverter rated power in watts, queried from device detail."""
        if self._max_power_w is None:
            detail = self.get_detail()
            capacity_kw: int = detail.get("capacity", 0)
            if capacity_kw <= 0:
                raise RuntimeError(
                    "Could not determine inverter capacity from device detail"
                )
            self._max_power_w = capacity_kw * self.CAPACITY_TO_FD_PWR
            self._device_type = detail.get("deviceType")
        return self._max_power_w

    @property
    def device_type(self) -> str | None:
        """Inverter model name, cached from device detail."""
        return self._device_type

    @classmethod
    def auto_detect(cls, client: FoxESSClient) -> Inverter:
        """Create an Inverter for the first device found on the account."""
        result: Any = client.post(
            "/op/v0/device/list", {"currentPage": 1, "pageSize": 10}
        )
        devices: list[dict[str, Any]] = result.get("data", [])
        if not devices:
            raise RuntimeError("No devices found on this account")
        sn: str = devices[0]["deviceSN"]
        return cls(client, sn)

    # --- State of Charge ---

    def get_soc(self) -> float:
        """Get the current battery state of charge (%)."""
        result: Any = self.client.post(
            "/op/v0/device/real/query",
            {"sn": self.sn, "variables": ["SoC"]},
        )
        data = _parse_real_time(result)
        if "SoC" in data:
            return float(data["SoC"])
        raise RuntimeError("SoC not found in API response")

    def get_battery_status(self) -> dict[str, Any]:
        """Get battery status: SoC, power, temperature, residual energy."""
        variables = [
            "SoC",
            "batChargePower",
            "batDischargePower",
            "batTemperature",
            "batVolt",
            "batCurrent",
        ]
        result: Any = self.client.post(
            "/op/v0/device/real/query",
            {"sn": self.sn, "variables": variables},
        )
        return _parse_real_time(result)

    # --- Min SoC Settings ---

    def get_min_soc(self) -> MinSocSettings:
        """Get min SoC settings."""
        result: MinSocSettings = self.client.get(
            "/op/v0/device/battery/soc/get", {"sn": self.sn}
        )
        return result

    def set_min_soc(self, min_soc: int = 10, min_soc_on_grid: int = 10) -> None:
        """Set min SoC thresholds."""
        self.client.post(
            "/op/v0/device/battery/soc/set",
            {"sn": self.sn, "minSoc": min_soc, "minSocOnGrid": min_soc_on_grid},
        )

    # --- Scheduler / Work Mode ---

    def get_schedule(self) -> dict[str, Any]:
        """Get the current scheduler configuration.

        Returns a dict with 'enable' (int) and 'groups' (list of ScheduleGroup).
        When no scheduler is configured (e.g. mode set via app), the API
        returns ``null``; this method normalises that to an empty schedule.
        """
        result: Any = self.client.post(
            "/op/v0/device/scheduler/get", {"deviceSN": self.sn}
        )
        if result is None:
            sched: dict[str, Any] = {"enable": 0, "groups": []}
        else:
            sched = result
        self._schedule_cache = sched
        return sched

    def clear_schedule_cache(self) -> None:
        """Drop the schedule used for minute-boundary mode updates."""
        self._schedule_cache = None

    def work_mode_at(self, now: datetime.datetime | None = None) -> WorkMode | None:
        """Mode at *now* from the last fetched schedule. No API call.

        Returns ``None`` when no schedule has been fetched yet, so a
        minute tick before the first poll does not invent a mode.
        """
        if self._schedule_cache is None:
            return None
        groups = self._schedule_cache.get("groups") or []
        if not isinstance(groups, list):
            return None
        when = now if now is not None else datetime.datetime.now()
        return active_work_mode(groups, when)

    def _post_schedule(self, groups: list[ScheduleGroup], call_site: str) -> None:
        """POST groups to ``/scheduler/enable`` and emit a SCHEDULE_WRITE event.

        Every inverter schedule write flows through this helper so replay
        harnesses observe one ``schedule_write`` event per API call,
        regardless of whether the caller used :meth:`set_schedule` or
        :meth:`set_work_mode`.  Payload shape matches the docstring in
        :mod:`smart_battery.events`: the groups list as written to the
        API plus whatever the API returned.  The POST runs first so a
        failing write does not produce a misleading event.
        """
        response = self.client.post(
            _SCHEDULE_ENDPOINT,
            {"deviceSN": self.sn, "groups": groups},
        )
        # Copy the groups list defensively so downstream payload
        # consumers cannot mutate the caller's data through the event.
        emit_event(
            _LOGGER,
            SCHEDULE_WRITE,
            groups=[dict(g) for g in groups],
            response=response,
            endpoint=_SCHEDULE_ENDPOINT,
            call_site=call_site,
        )

    def set_work_mode(
        self,
        mode: WorkMode,
        min_soc_on_grid: int = 11,
        fd_soc: int = 11,
        fd_pwr: int | None = None,
        api_min_soc: int = 11,
    ) -> None:
        """Set the inverter to a single work mode for the entire day.

        Args:
            mode: The work mode to set.
            min_soc_on_grid: Minimum SoC to maintain while on-grid (%).
            fd_soc: Target SoC for force discharge, stop at this level (%).
            fd_pwr: Power limit (watts). None uses inverter rated power.
            api_min_soc: Minimum fdSoc accepted by the API (default 11).

        The FoxESS API requires ``fdSoc >= api_min_soc`` and
        ``minSocOnGrid <= fdSoc``.
        """
        if fd_pwr is None:
            fd_pwr = self.max_power_w

        # ForceCharge typically wants a high target SoC
        if mode == WorkMode.FORCE_CHARGE and fd_soc <= api_min_soc:
            fd_soc = 100

        fd_soc = max(fd_soc, api_min_soc)
        min_soc_on_grid = min(min_soc_on_grid, fd_soc)

        group: ScheduleGroup = {
            "enable": 1,
            "startHour": 0,
            "startMinute": 0,
            "endHour": 23,
            "endMinute": 59,
            "workMode": mode.value,
            "minSocOnGrid": min_soc_on_grid,
            "fdSoc": fd_soc,
            "fdPwr": fd_pwr,
        }
        self._post_schedule([group], call_site="Inverter.set_work_mode")

    def set_schedule(self, groups: list[ScheduleGroup]) -> None:
        """Set arbitrary scheduler time segments for fine-grained control.

        Each group dict should have: enable, startHour, startMinute,
        endHour, endMinute, workMode, minSocOnGrid, fdSoc, fdPwr.
        """
        self._post_schedule(list(groups), call_site="Inverter.set_schedule")

    # --- Convenience methods ---

    def self_use(self, min_soc_on_grid: int = 11, api_min_soc: int = 11) -> None:
        """Switch to self-use mode (default operating mode)."""
        self.set_work_mode(
            WorkMode.SELF_USE,
            min_soc_on_grid=min_soc_on_grid,
            api_min_soc=api_min_soc,
        )

    def force_charge(self, min_soc_on_grid: int = 11, target_soc: int = 100) -> None:
        """Force charge the battery from grid + PV.

        Args:
            min_soc_on_grid: Minimum SoC while on-grid (%).
            target_soc: Charge up to this SoC level (%).
        """
        self.set_work_mode(
            WorkMode.FORCE_CHARGE,
            min_soc_on_grid=min_soc_on_grid,
            fd_soc=target_soc,
        )

    def force_discharge(
        self,
        min_soc: int = 11,
        power: int | None = None,
        min_soc_on_grid: int = 11,
        api_min_soc: int = 11,
    ) -> None:
        """Force discharge the battery.

        Args:
            min_soc: Stop discharging at this SoC level (%).
            power: Discharge power limit in watts. None uses inverter rated power.
            min_soc_on_grid: Minimum SoC while on-grid (%).
        """
        self.set_work_mode(
            WorkMode.FORCE_DISCHARGE,
            min_soc_on_grid=min_soc_on_grid,
            fd_soc=min_soc,
            fd_pwr=power,
            api_min_soc=api_min_soc,
        )

    # --- Query current mode ---

    def get_current_mode(self, now: datetime.datetime | None = None) -> WorkMode | None:
        """Get the work mode that is active right now.

        Reads the scheduler and returns the enabled group's mode whose
        window contains *now*. Returns ``None`` when no enabled group
        covers that minute (the inverter is then in self-use). The
        fetched groups are cached so a later :meth:`work_mode_at` can
        follow the clock without another API call.
        """
        schedule = self.get_schedule()
        groups = schedule.get("groups") or []
        if not isinstance(groups, list):
            groups = []
        when = now if now is not None else datetime.datetime.now()
        return active_work_mode(groups, when)

    def get_status_summary(self) -> dict[str, Any]:
        """Get a combined summary of current mode, SoC, and battery state."""
        battery = self.get_battery_status()
        current_mode = self.get_current_mode()
        min_soc = self.get_min_soc()
        return {
            "mode": current_mode.value if current_mode else "Unknown",
            "soc": battery.get("SoC"),
            "charge_power_kw": battery.get("batChargePower"),
            "discharge_power_kw": battery.get("batDischargePower"),
            "temperature_c": battery.get("batTemperature"),
            "min_soc": min_soc.get("minSoc"),
            "min_soc_on_grid": min_soc.get("minSocOnGrid"),
        }

    # --- Plant / Device Info ---

    def get_plant_id(self) -> str:
        """Return the plantId of the station that contains this inverter.

        A single-plant account returns that plant's ``stationID`` from
        ``/op/v0/plant/list`` and does not query devices — the same call
        this integration has always made.

        A multi-plant account resolves the station that contains
        ``self.sn`` (device list, then device detail, then each plant's
        module list). When nothing contains the serial, this raises
        instead of using ``plants[0]``, so callers leave the WebSocket
        down and stay on REST.
        """
        result: Any = self.client.post(
            _PLANT_LIST, {"currentPage": 1, "pageSize": _PAGE_SIZE}
        )
        plants, total = _page_rows(result)
        if len(plants) == 1 and (total is None or total <= 1):
            return str(plants[0]["stationID"])
        if not plants and (total is None or total == 0):
            raise RuntimeError("No plants found on this account")
        if (total is not None and total > len(plants)) or (
            total is None and len(plants) >= _PAGE_SIZE
        ):
            plants = self._collect_pages(_PLANT_LIST)
        if len(plants) == 1:
            return str(plants[0]["stationID"])
        if not plants:
            raise RuntimeError("No plants found on this account")

        station_id = self._station_for_serial(plants)
        if station_id is None:
            self._log_unresolved_plant(plants)
            raise RuntimeError(
                f"No FoxESS plant contains inverter serial {self.sn}; "
                "refusing to use the first plant for the WebSocket"
            )
        _LOGGER.info(
            "Resolved plant %s for inverter serial %s (%d plants on the account)",
            station_id,
            self.sn,
            len(plants),
        )
        return station_id

    def _collect_pages(self, path: str) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for page in range(1, _MAX_PAGES + 1):
            result: Any = self.client.post(
                path, {"currentPage": page, "pageSize": _PAGE_SIZE}
            )
            rows, total = _page_rows(result)
            items.extend(rows)
            short_page = not rows or len(rows) < _PAGE_SIZE
            complete = total is not None and len(items) >= total
            if short_page or complete:
                break
        return items

    def _station_for_serial(self, plants: list[dict[str, Any]]) -> str | None:
        """Return the station id for ``self.sn``, or None when none matches.

        Raises the last lookup error when every source failed, so an
        outage is not reported as "serial not on any plant". Never
        returns ``plants[0]``.
        """
        last_error: Exception | None = None
        any_success = False

        try:
            station_id = self._station_from_device_list()
        except Exception as err:
            last_error = err
            _LOGGER.warning("Device list lookup for serial %s failed: %s", self.sn, err)
        else:
            any_success = True
            if station_id:
                return station_id

        try:
            station_id = self._station_from_device_detail()
        except Exception as err:
            last_error = err
            _LOGGER.warning(
                "Device detail lookup for serial %s failed: %s", self.sn, err
            )
        else:
            any_success = True
            if station_id:
                return station_id

        try:
            station_id = self._station_from_plant_modules(plants)
        except Exception as err:
            last_error = err
            _LOGGER.warning(
                "Plant detail lookup for serial %s failed: %s", self.sn, err
            )
        else:
            any_success = True
            if station_id:
                return station_id

        if not any_success and last_error is not None:
            _LOGGER.error(
                "Could not resolve a plant for inverter serial %s; "
                "not using the first listed plant (%s) for the WebSocket",
                self.sn,
                plants[0].get("stationID"),
            )
            raise last_error
        return None

    def _station_from_device_list(self) -> str | None:
        for device in self._collect_pages(_DEVICE_LIST):
            if not _serial_equal(device.get("deviceSN"), self.sn):
                continue
            station_id = _station_id(device)
            if station_id:
                return station_id
        return None

    def _station_from_device_detail(self) -> str | None:
        detail: Any = self.client.get(_DEVICE_DETAIL, {"sn": self.sn})
        if not isinstance(detail, dict):
            return None
        named = detail.get("deviceSN")
        mismatched = (
            isinstance(named, str)
            and named.strip()
            and not _serial_equal(named, self.sn)
        )
        if mismatched:
            _LOGGER.warning(
                "Device detail for serial %s returned deviceSN %s; ignoring it",
                self.sn,
                named,
            )
            return None
        return _station_id(detail)

    def _station_from_plant_modules(self, plants: list[dict[str, Any]]) -> str | None:
        """Match ``self.sn`` against each plant's ``/op/v0/plant/detail`` modules."""
        last_error: Exception | None = None
        any_success = False
        for plant in plants:
            station_id = _station_id(plant)
            if station_id is None:
                continue
            try:
                detail: Any = self.client.get(_PLANT_DETAIL, {"id": station_id})
            except Exception as err:
                last_error = err
                _LOGGER.warning(
                    "Plant detail for %s failed while matching serial %s: %s",
                    station_id,
                    self.sn,
                    err,
                )
            else:
                any_success = True
                if self._modules_contain_serial(detail):
                    return station_id
        if not any_success and last_error is not None:
            raise last_error
        return None

    def _modules_contain_serial(self, detail: Any) -> bool:
        if not isinstance(detail, dict):
            return False
        modules = detail.get("modules")
        if not isinstance(modules, list):
            return False
        for module in modules:
            if not isinstance(module, dict):
                continue
            if _serial_equal(module.get("deviceSN"), self.sn) or _serial_equal(
                module.get("sn"), self.sn
            ):
                return True
        return False

    def _log_unresolved_plant(self, plants: list[dict[str, Any]]) -> None:
        described = ", ".join(
            f"{plant.get('name', '?')}={plant.get('stationID', '?')}"
            for plant in plants
        )
        _LOGGER.error(
            "Inverter serial %s is not in any of the %d plants on this "
            "FoxESS account (%s). Refusing to subscribe the WebSocket to "
            "the first plant (%s); real-time data will stay on REST polling.",
            self.sn,
            len(plants),
            described,
            plants[0].get("stationID"),
        )

    def get_detail(self) -> dict[str, Any]:
        """Get device detail including battery model and capacity."""
        result: dict[str, Any] = self.client.get(
            "/op/v0/device/detail", {"sn": self.sn}
        )
        return result

    def get_real_time(self, variables: list[str]) -> dict[str, Any]:
        """Query arbitrary real-time variables."""
        result: Any = self.client.post(
            "/op/v0/device/real/query",
            {"sn": self.sn, "variables": variables},
        )
        return _parse_real_time(result)

//! Pure-Rust AT-SPI2 accessibility client over D-Bus (`zbus`), providing
//! application enumeration, semantic element search, bounding boxes, and
//! coordinate snapping to UI control centers.

use anyhow::{Result, anyhow};
use serde::{Deserialize, Serialize};
use zbus::zvariant::OwnedObjectPath;
use zbus::{Connection, Proxy};

use crate::runtime::Rect;

const REGISTRY_BUS: &str = "org.a11y.atspi.Registry";
const REGISTRY_ROOT: &str = "/org/a11y/atspi/accessible/root";

const IFACE_ACCESSIBLE: &str = "org.a11y.atspi.Accessible";
const IFACE_COMPONENT: &str = "org.a11y.atspi.Component";
const IFACE_ACTION: &str = "org.a11y.atspi.Action";
const IFACE_TEXT: &str = "org.a11y.atspi.Text";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AtspiApp {
    pub name: String,
    pub bus_name: String,
    pub object_path: String,
    pub pid: Option<u32>,
    pub child_count: i32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AtspiElement {
    pub app: String,
    pub role: String,
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bounds: Option<Rect>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub center: Option<(i32, i32)>,
    pub states: Vec<String>,
    pub actions: Vec<String>,
}

pub struct AtspiClient {
    conn: Connection,
}

impl AtspiClient {
    pub async fn connect() -> Result<Self> {
        let session = Connection::session()
            .await
            .map_err(|e| anyhow!("failed to connect to D-Bus session bus: {e}"))?;
        let bus_proxy = Proxy::new(&session, "org.a11y.Bus", "/org/a11y/bus", "org.a11y.Bus")
            .await
            .map_err(|e| anyhow!("AT-SPI2 bus unavailable: {e}"))?;
        let addr: String = bus_proxy
            .call("GetAddress", &())
            .await
            .map_err(|e| anyhow!("AT-SPI2 GetAddress failed: {e}"))?;
        if addr.trim().is_empty() {
            return Err(anyhow!("AT-SPI2 returned an empty bus address"));
        }
        let conn = zbus::connection::Builder::address(addr.as_str())
            .map_err(|e| anyhow!("invalid AT-SPI2 bus address '{addr}': {e}"))?
            .build()
            .await
            .map_err(|e| anyhow!("failed to connect to AT-SPI2 bus: {e}"))?;
        Ok(Self { conn })
    }

    pub async fn is_available() -> bool {
        Self::connect().await.is_ok()
    }

    pub async fn list_apps(&self) -> Result<Vec<AtspiApp>> {
        let root = Proxy::new(&self.conn, REGISTRY_BUS, REGISTRY_ROOT, IFACE_ACCESSIBLE)
            .await
            .map_err(|e| anyhow!("AT-SPI2 registry proxy failed: {e}"))?;
        let children: Vec<(String, OwnedObjectPath)> = root
            .call("GetChildren", &())
            .await
            .map_err(|e| anyhow!("AT-SPI2 GetChildren on registry failed: {e}"))?;

        let dbus_proxy = Proxy::new(
            &self.conn,
            "org.freedesktop.DBus",
            "/org/freedesktop/DBus",
            "org.freedesktop.DBus",
        )
        .await
        .ok();

        let mut apps = Vec::new();
        for (bus, path) in children {
            let Ok(proxy) =
                Proxy::new(&self.conn, bus.as_str(), path.as_str(), IFACE_ACCESSIBLE).await
            else {
                continue;
            };
            let name: String = proxy.get_property("Name").await.unwrap_or_default();
            let child_count: i32 = proxy.get_property("ChildCount").await.unwrap_or(0);
            let pid = match &dbus_proxy {
                Some(dp) => dp
                    .call::<_, _, u32>("GetConnectionUnixProcessID", &(bus.as_str(),))
                    .await
                    .ok(),
                None => None,
            };
            apps.push(AtspiApp {
                name,
                bus_name: bus,
                object_path: path.to_string(),
                pid,
                child_count,
            });
        }
        Ok(apps)
    }

    /// Searches AT-SPI2 applications for elements matching `query` (substring on
    /// name or text) and/or `role` (substring), returning bounds and center
    /// coordinates for coordinate snapping.
    pub async fn find_elements(
        &self,
        query: Option<&str>,
        role: Option<&str>,
        max_results: usize,
    ) -> Result<Vec<AtspiElement>> {
        let apps = self.list_apps().await?;
        let max_results = max_results.clamp(1, 100);
        let q_lower = query
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty());
        let r_lower = role
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty());

        let mut ctx = SearchCtx {
            conn: &self.conn,
            query: q_lower,
            role: r_lower,
            max_results,
            max_depth: 16,
            visited: 0,
            max_visited: 1500,
            matches: Vec::new(),
        };

        for app in &apps {
            if ctx.matches.len() >= max_results || ctx.visited >= ctx.max_visited {
                break;
            }
            ctx.walk(&app.name, &app.bus_name, &app.object_path, 0)
                .await;
        }
        Ok(ctx.matches)
    }
}

/// Snaps a target pixel coordinate `(x, y)` to the nearest matching AT-SPI
/// element center if within `max_distance_px` or directly inside its bounds.
pub fn snap_to_element(
    elements: &[AtspiElement],
    x: i32,
    y: i32,
    max_distance_px: i32,
) -> Option<(i32, i32, &AtspiElement)> {
    let mut best: Option<(i64, i32, i32, &AtspiElement)> = None;
    let max_d2 = i64::from(max_distance_px) * i64::from(max_distance_px);

    for el in elements {
        let Some(bounds) = el.bounds else {
            continue;
        };
        let (cx, cy) = el.center.unwrap_or_else(|| bounds.center());
        let dx = i64::from(cx - x);
        let dy = i64::from(cy - y);
        let d2 = dx * dx + dy * dy;
        let inside = bounds.contains(x, y);
        if !inside && d2 > max_d2 {
            continue;
        }
        let score = if inside { d2 / 4 } else { d2 };
        if best.is_none_or(|(best_score, _, _, _)| score < best_score) {
            best = Some((score, cx, cy, el));
        }
    }
    best.map(|(_, cx, cy, el)| (cx, cy, el))
}

struct SearchCtx<'a> {
    conn: &'a Connection,
    query: Option<String>,
    role: Option<String>,
    max_results: usize,
    max_depth: usize,
    visited: usize,
    max_visited: usize,
    matches: Vec<AtspiElement>,
}

impl SearchCtx<'_> {
    fn walk<'a>(
        &'a mut self,
        app_name: &'a str,
        bus: &'a str,
        path: &'a str,
        depth: usize,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send + 'a>> {
        Box::pin(async move {
            if depth > self.max_depth
                || self.matches.len() >= self.max_results
                || self.visited >= self.max_visited
            {
                return;
            }
            self.visited += 1;

            let Ok(proxy) = Proxy::new(self.conn, bus, path, IFACE_ACCESSIBLE).await else {
                return;
            };
            let role: String = proxy.call("GetRoleName", &()).await.unwrap_or_default();
            let raw_states: Vec<u32> = proxy.call("GetState", &()).await.unwrap_or_default();
            let states = decode_states(&raw_states);
            if depth >= 1 && states.iter().any(|s| s == "defunct") {
                return;
            }

            let name: String = proxy.get_property("Name").await.unwrap_or_default();
            let ifaces: Vec<String> = proxy.call("GetInterfaces", &()).await.unwrap_or_default();
            let has_component = ifaces.iter().any(|i| i == IFACE_COMPONENT);
            let has_action = ifaces.iter().any(|i| i == IFACE_ACTION);
            let has_text = ifaces.iter().any(|i| i == IFACE_TEXT);

            let role_ok = match &self.role {
                Some(r) => role.to_ascii_lowercase().contains(r),
                None => true,
            };

            let text = if has_text && self.query.is_some() {
                read_text_value(self.conn, bus, path).await
            } else {
                None
            };

            let query_ok = match &self.query {
                Some(q) => {
                    name.to_ascii_lowercase().contains(q)
                        || text
                            .as_deref()
                            .is_some_and(|t| t.to_ascii_lowercase().contains(q))
                }
                None => !name.trim().is_empty() || has_action,
            };

            if depth >= 1 && role_ok && query_ok {
                let bounds = if has_component {
                    read_bounds(self.conn, bus, path).await
                } else {
                    None
                };
                let actions = if has_action {
                    read_actions(self.conn, bus, path).await
                } else {
                    Vec::new()
                };
                let center = bounds.map(Rect::center);
                self.matches.push(AtspiElement {
                    app: app_name.to_owned(),
                    role,
                    name,
                    text,
                    bounds,
                    center,
                    states,
                    actions,
                });
            }

            if self.matches.len() >= self.max_results {
                return;
            }
            if let Ok(children) = proxy
                .call::<_, _, Vec<(String, OwnedObjectPath)>>("GetChildren", &())
                .await
            {
                for (cbus, cpath) in children {
                    if self.matches.len() >= self.max_results || self.visited >= self.max_visited {
                        break;
                    }
                    self.walk(app_name, &cbus, cpath.as_str(), depth + 1).await;
                }
            }
        })
    }
}

async fn read_actions(conn: &Connection, bus: &str, path: &str) -> Vec<String> {
    let Ok(proxy) = Proxy::new(conn, bus, path, IFACE_ACTION).await else {
        return Vec::new();
    };
    proxy
        .call::<_, _, Vec<(String, String, String)>>("GetActions", &())
        .await
        .unwrap_or_default()
        .into_iter()
        .map(|(n, _, _)| n)
        .filter(|n| !n.is_empty())
        .collect()
}

async fn read_bounds(conn: &Connection, bus: &str, path: &str) -> Option<Rect> {
    let proxy = Proxy::new(conn, bus, path, IFACE_COMPONENT).await.ok()?;
    let (x, y, w, h): (i32, i32, i32, i32) = proxy.call("GetExtents", &(0u32,)).await.ok()?;
    if w > 0 && h > 0 {
        Some(Rect {
            x,
            y,
            width: w,
            height: h,
        })
    } else {
        None
    }
}

async fn read_text_value(conn: &Connection, bus: &str, path: &str) -> Option<String> {
    let proxy = Proxy::new(conn, bus, path, IFACE_TEXT).await.ok()?;
    let txt: String = proxy.call("GetText", &(0i32, 200i32)).await.ok()?;
    let trimmed = txt.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_owned())
    }
}

pub fn decode_states(words: &[u32]) -> Vec<String> {
    const STATES: &[(usize, &str)] = &[
        (1, "active"),
        (4, "checked"),
        (5, "collapsed"),
        (6, "defunct"),
        (7, "editable"),
        (8, "enabled"),
        (10, "expanded"),
        (11, "focusable"),
        (12, "focused"),
        (16, "modal"),
        (20, "pressed"),
        (23, "selected"),
        (25, "showing"),
        (30, "visible"),
        (42, "read-only"),
    ];
    let mut out = Vec::new();
    for &(bit, name) in STATES {
        let word = bit / 32;
        let offset = bit % 32;
        if let Some(&bits) = words.get(word)
            && (bits & (1u32 << offset)) != 0
        {
            out.push(name.to_owned());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snaps_near_click_to_element_center() {
        let elements = vec![
            AtspiElement {
                app: "browser".into(),
                role: "push button".into(),
                name: "Submit".into(),
                text: None,
                bounds: Some(Rect {
                    x: 100,
                    y: 200,
                    width: 80,
                    height: 30,
                }),
                center: Some((140, 215)),
                states: vec!["enabled".into()],
                actions: vec!["press".into()],
            },
            AtspiElement {
                app: "browser".into(),
                role: "push button".into(),
                name: "Cancel".into(),
                text: None,
                bounds: Some(Rect {
                    x: 300,
                    y: 200,
                    width: 80,
                    height: 30,
                }),
                center: Some((340, 215)),
                states: vec!["enabled".into()],
                actions: vec!["press".into()],
            },
        ];
        let snapped = snap_to_element(&elements, 130, 210, 32).unwrap();
        assert_eq!((snapped.0, snapped.1), (140, 215));
        assert_eq!(snapped.2.name, "Submit");
        assert!(snap_to_element(&elements, 900, 900, 32).is_none());
    }
}

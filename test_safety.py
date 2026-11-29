import os
import tempfile
import threading
import time
import unittest
from datetime import datetime, timedelta, timezone

import rating
from safety import classify, Area, daylight, dist, is_open
from tiles import MAX_TILES, MAX_TRIP_M, MAX_TRIP_PAD_M, TILE, TileStore, TooFar, png_pixels, tiles_near

IST = timezone(timedelta(hours=5, minutes=30))
NIGHT, LATE, NOON = (datetime(2026, 10, 25, h, 0, tzinfo=IST) for h in (22, 2, 12))

# A sits west of B. The direct way is a short, dark footway. The 1.4x detour north is a
# lit residential street with lamps and shops that are open until 23:00.
A, B = (28.0, 77.0), (28.0, 77.003)
NORTH = [(28.0, 77.0), (28.0005, 77.0), (28.0005, 77.001), (28.0005, 77.002), (28.0005, 77.003), (28.0, 77.003)]


def way(wid, ids, pts, **tags):
    return {"type": "way", "id": wid, "nodes": ids, "geometry": [{"lat": a, "lon": b} for a, b in pts], "tags": tags}


def node(nid, pt, **tags):
    return {"type": "node", "id": nid, "lat": pt[0], "lon": pt[1], "tags": tags}


def fixture():
    els = [
        way(1, [1, 2], [A, B], highway="footway", lit="no"),
        way(2, [1, 10, 11, 12, 13, 2], NORTH, highway="residential", name="Market Road"),
        way(3, [11, 20], [(28.0005, 77.001), (28.0012, 77.001)], highway="service"),  # dead-end lane off the street
    ]
    for i, ((a1, o1), (a2, o2)) in enumerate(zip(NORTH, NORTH[1:])):
        for k in range(4):  # a lamp about every 35 m
            els.append(node(100 + 4 * i + k, (a1 + (a2 - a1) * k / 4 + 0.0001, o1 + (o2 - o1) * k / 4), highway="street_lamp"))
        els.append(node(200 + i, ((a1 + a2) / 2 + 0.0002, (o1 + o2) / 2), shop="convenience",
                        opening_hours="Mo-Su 08:00-23:00", name=f"Shop {i}"))
    els.append(node(300, (28.0007, 77.0025), amenity="pharmacy", opening_hours="24/7", name="City Pharmacy"))
    return {"elements": els}


def overture_fixture():
    """The fixture streets as Overture segments, linked to their OSM ways."""
    return {"elements": [{**el, "id": f"ovr{el['id']}", "tags": {"highway": el["tags"]["highway"], "overture_road": "yes", "osm_way": el["id"]}}
                         for el in fixture()["elements"] if el["type"] == "way"]}


class RouteTest(unittest.TestCase):
    def setUp(self):
        self.area = Area(fixture())

    def kinds(self, when):
        return {r["kind"]: r for r in self.area.routes(A, B, when)}

    def test_night_safest_takes_lit_street(self):
        r = self.kinds(NIGHT)
        self.assertGreater(r["safest"]["length_m"], 350)
        self.assertLess(r["fastest"]["length_m"], 300)
        self.assertGreater(r["safest"]["score"], r["fastest"]["score"])
        self.assertTrue(any("confirmed open as you pass" in s for s in r["safest"]["reasons"]))
        self.assertIn("Lighting", r["safest"]["factors"])
        self.assertIn("Street lamps (OpenStreetMap)", r["safest"]["sources"])

    def test_identical_routes_are_flagged(self):
        r = self.kinds(NIGHT)
        self.assertEqual(r["balanced"]["same_as"], "fastest")  # the lit detour is 1.4x, too long to count as balanced
        self.assertIsNone(r["safest"]["same_as"])

    def test_every_way_is_scored_and_ranked(self):
        r = self.kinds(NIGHT)
        self.assertEqual(r["safest"]["checked"], 2)  # the footway and the market street; wiggles are merged
        self.assertEqual(r["safest"]["rank"], 1)
        self.assertEqual(r["fastest"]["rank"], 2)
        self.assertEqual([c["rank"] for c in r["safest"]["compared"]], [1, 2])
        why = " ".join(r["safest"]["why"])
        self.assertIn("next best of the 2 ways scanned", why)
        self.assertIn("More of it is lit: 100% vs 0%", why)
        grid = []  # a 4x4 block grid has many ways through it, and the search must find several of them
        for i in range(5):
            grid.append(way(100 + i, [10 * i + j for j in range(5)], [(28.0 + 0.001 * i, 77.0 + 0.001 * j) for j in range(5)], highway="residential"))
            grid.append(way(200 + i, [10 * j + i for j in range(5)], [(28.0 + 0.001 * j, 77.0 + 0.001 * i) for j in range(5)], highway="residential"))
        routes = Area({"elements": grid}).routes((28.0, 77.0), (28.004, 77.004), NIGHT)
        self.assertGreaterEqual(routes[0]["checked"], 3)
        others = routes[3:]  # every scanned route comes back, so the table can show any of them on the map
        self.assertEqual(len(routes) - sum(r["same_as"] is not None for r in routes[:3]), routes[0]["checked"])
        self.assertEqual([r["rank"] for r in others], sorted(r["rank"] for r in others))
        self.assertTrue(all(r["kind"] == f"#{r['rank']}" for r in others))
        self.assertEqual(routes[0]["score"], max(r["score"] for r in routes))  # Safest never shows a lower number than another tab

    def test_shops_closed_lowers_score(self):
        self.assertLess(self.kinds(LATE)["safest"]["score"], self.kinds(NIGHT)["safest"]["score"])

    def test_harassment_report_lowers_score(self):
        before = self.kinds(NIGHT)["safest"]["score"]
        self.area.add_report({"lat": 28.0005, "lon": 77.0015, "type": "harassment", "ts": time.time()})
        self.assertLess(self.kinds(NIGHT)["safest"]["score"], before)

    def test_incident_at_same_hour_counts_more(self):
        when = NIGHT.timestamp()
        evening = Area(fixture(), incidents=[{"lat": 28.0005, "lon": 77.0015, "type": "assault", "hour": 22, "ts": when}])
        morning = Area(fixture(), incidents=[{"lat": 28.0005, "lon": 77.0015, "type": "assault", "hour": 9, "ts": when}])
        s = lambda a: {r["kind"]: r for r in a.routes(A, B, NIGHT)}["safest"]["score"]
        self.assertLess(s(evening), s(morning))

    def test_dead_end_lane_has_no_way_out(self):
        lane = next(e for e in self.area.edges if e["highway"] == "service")
        street = next(e for e in self.area.edges if e["highway"] == "residential")
        way_out = lambda e: rating.factors(self.area, e, NIGHT, 0)["openness"]["value"]  # Safetipin Openness
        self.assertEqual(lane["dead_ends"], 1)
        self.assertLess(way_out(lane), way_out(street))

    def test_park_hurts_at_night_only(self):
        osm = fixture()
        park = [(28.0004, 77.0), (28.0004, 77.003), (27.9996, 77.003), (27.9996, 77.0), (28.0004, 77.0)]
        osm["elements"].append(way(9, list(range(900, 905)), park, leisure="park"))
        area = Area(osm)
        foot = next(e for e in area.edges if e["highway"] == "footway")
        self.assertEqual(foot["zones"], ["park"])
        f = lambda when, light: rating.factors(area, foot, when, light)["openness"]["value"]  # Safetipin Openness
        self.assertLess(f(NIGHT, 0), f(NOON, 1))

    def test_turn_by_turn(self):
        r = self.area.routes(A, (28.0012, 77.001), NIGHT)[0]
        texts = [st["text"] for st in r["steps"]]
        self.assertEqual(texts[0], "Head north on Market Road")
        self.assertIn("Turn left onto the lane", texts)
        self.assertEqual(r["steps"][-1]["turn"], "arrive")
        self.assertEqual(r["turns"], 1)

    def test_a_hop_onto_a_slip_road_and_back_is_not_two_turns(self):
        # Aurobindo Marg at Lado Sarai: the route steps onto a parallel slip road for ~60 m and back, which read as
        # "Turn left ... Turn right ..." to a driver (live check, 24 Nov 2026)
        main = dict(highway="trunk", name="Aurobindo Marg")
        slip = [(28.0, 77.002), (28.0001, 77.0022), (28.0001, 77.0024), (28.0, 77.0026)]
        area = Area({"elements": [way(1, [1, 2], [(28.0, 77.0), (28.0, 77.002)], **main),
                                  way(2, [2, 3, 4, 5], slip, highway="trunk_link"),
                                  way(3, [5, 6], [(28.0, 77.0026), (28.0, 77.005)], **main)]})
        r = area.routes((28.0, 77.0), (28.0, 77.005), NOON, mode="car")[0]
        self.assertEqual([st["turn"] for st in r["steps"]], ["depart", "arrive"], [st["text"] for st in r["steps"]])
        self.assertEqual(r["turns"], 0)

    def test_weaving_between_parallel_unnamed_ways_is_not_a_string_of_turns(self):
        # Aurobindo Marg at Lado Sarai, live 24 Nov 2026: the route weaves between two unnamed parallel ways ~30 m
        # apart, 33-74 m per leg, which read as "Turn left, Turn right, Turn left ..." for 400 m
        pts = [(28.002, 77.0), (28.0, 77.0)] + [(28.0 - 0.0003 * k, 77.0003 * (k % 2) + 77.0 * (1 - k % 2)) for k in range(1, 8)]
        end = (pts[-1][0] - 0.002, pts[-1][1])
        els = [way(1, [1, 2], pts[:2], highway="trunk", name="Aurobindo Marg")]
        for k in range(1, len(pts) - 1):
            els.append(way(1 + k, [1 + k, 2 + k], pts[k:k + 2], highway="trunk"))
            els.append(way(100 + k, [1 + k, 100 + k], [pts[k], (pts[k][0], pts[k][1] - 0.0004)], highway="service"))  # a side lane: a junction
        els.append(way(50, [len(pts), 51], [pts[-1], end], highway="trunk", name="Pandit Trilok Chandra Sharma Marg"))
        r = Area({"elements": els}).routes(pts[0], end, NOON, mode="car")[0]
        steps = [st for st in r["steps"] if st["turn"] not in ("depart", "arrive")]
        weave = [(a["text"], b["text"]) for a, b in zip(steps, steps[1:])
                 if b["dist"] - a["dist"] < 80 and {a["turn"].split()[-1], b["turn"].split()[-1]} == {"left", "right"}]
        self.assertEqual(weave, [], [st["text"] for st in r["steps"]])
        self.assertIn("Pandit Trilok Chandra Sharma Marg", r["steps"][-2]["text"])

    def test_two_close_turns_the_same_way_both_stay(self):
        # round a small block: left, then left again 50 m on, is two real turns, not a weave
        els = [way(1, [1, 2], [(28.0, 77.0), (28.002, 77.0)], highway="residential", name="A Road"),
               way(2, [2, 3], [(28.002, 77.0), (28.002, 76.9995)], highway="residential", name="B Lane"),
               way(3, [3, 4], [(28.002, 76.9995), (28.0, 76.9995)], highway="residential", name="C Lane"),
               way(4, [2, 5], [(28.002, 77.0), (28.0025, 77.0)], highway="residential", name="A Road"),
               way(5, [3, 6], [(28.002, 76.9995), (28.002, 76.999)], highway="residential", name="B Lane")]
        r = Area({"elements": els}).routes((28.0, 77.0), (28.0, 76.9995), NOON, mode="car")[0]
        self.assertEqual([st["text"] for st in r["steps"]][1:3], ["Turn left onto B Lane", "Turn left onto C Lane"])

    def test_a_right_left_jog_into_a_lane_keeps_both_turns(self):
        # live 24 Nov 2026, Lajpat Nagar market: "Turn right onto the lane" then a left 21 m on was merged into
        # "Continue onto the lane", telling a walker to go straight where she must turn right
        els = [way(1, [1, 2], [(28.0, 77.0), (28.002, 77.0)], highway="residential", name="Market Road"),
               way(2, [2, 5], [(28.002, 77.0), (28.004, 77.0)], highway="residential", name="Market Road"),
               way(3, [2, 3], [(28.002, 77.0), (28.002, 77.0002)], highway="footway", name="the lane"),
               way(4, [3, 4], [(28.002, 77.0002), (28.004, 77.0002)], highway="footway", name="the lane"),
               way(5, [3, 6], [(28.002, 77.0002), (28.002, 77.0006)], highway="footway")]
        texts = [st["text"] for st in Area({"elements": els}).routes((28.0, 77.0), (28.004, 77.0002), NOON)[0]["steps"]]
        self.assertTrue(any(t.startswith("Turn right") for t in texts), texts)
        self.assertTrue(any(t.startswith("Turn left") for t in texts), texts)

    def test_stop_on_the_way(self):
        r = {x["kind"]: x for x in self.area.routes(A, B, NIGHT, via=[(28.0005, 77.0015)])}
        self.assertGreater(r["fastest"]["length_m"], 350)  # the short footway skips the stop, so every route goes north
        self.assertTrue(any(dist(c, (28.0005, 77.0015)) < 60 for c in r["fastest"]["coords"]))

    def test_priorities_raise_routes_with_wanted_places(self):
        plain = self.kinds(NIGHT)["safest"]
        keen = {r["kind"]: r for r in self.area.routes(A, B, NIGHT, prefer={"pharmacy": 3})}["safest"]
        self.assertGreater(keen["score"], plain["score"])
        self.assertTrue(any("medical stores" in x for x in keen["reasons"]))

    def test_signals_plug_in(self):
        import safety
        before = self.kinds(NIGHT)["safest"]
        hit = lambda pt, when: {"delta": -60, "warning": "Road closed for an event"} if pt[0] > 28.0003 else None
        safety.SIGNALS += [hit, lambda pt, when: 1 / 0]  # a broken signal is skipped
        try:
            after = next(r for r in self.area.routes(A, B, NIGHT) if r["coords"] == before["coords"])
        finally:
            del safety.SIGNALS[-2:]
        self.assertLess(after["score"], before["score"] - 20)
        self.assertTrue(any(w.startswith("Road closed for an event (") for w in after["warnings"]))

    def test_havens(self):
        h = self.area.havens_near((28.0007, 77.0024), LATE)
        self.assertEqual(h[0]["name"], "City Pharmacy")  # the only place open at 2 am


class WishTest(unittest.TestCase):
    """"Stay on main roads" / "near police" from the voice assistant steer the route search itself."""
    def area(self, highway="residential", police=False):
        els = [way(1, [1, 2], [A, B], highway="residential"), way(2, [1, 10, 11, 12, 13, 2], NORTH, highway=highway)]
        return Area({"elements": els + ([node(9, (28.0035, 77.0), amenity="police"), node(8, (28.0035, 77.003), amenity="police")] if police else [])})

    def test_main_roads_wish_takes_the_main_road(self):
        area = self.area(highway="primary")
        plain = {r["kind"]: r for r in area.routes(A, B, NOON)}
        wished = {r["kind"]: r for r in area.routes(A, B, NOON, wishes={"main"})}
        self.assertEqual(plain["fastest"]["stats"]["main_pct"], 0)  # the short side street
        self.assertEqual(wished["fastest"]["stats"]["main_pct"], 100)  # 1.4x longer, but on the main road
        self.assertEqual(wished["safest"]["stats"]["main_pct"], 100)

    def test_police_wish_passes_the_police_station(self):
        area = self.area(police=True)
        # every part of the north street is within 400 m of a police station; the middle of the direct street isn't
        plain = {r["kind"]: r for r in area.routes(A, B, NOON)}
        wished = {r["kind"]: r for r in area.routes(A, B, NOON, wishes={"police"})}
        self.assertLess(plain["fastest"]["length_m"], 300)
        self.assertGreater(wished["fastest"]["length_m"], 350)

    def test_no_wish_leaves_routes_unchanged(self):
        area = self.area(highway="primary")
        self.assertEqual([r["coords"] for r in area.routes(A, B, NOON)], [r["coords"] for r in area.routes(A, B, NOON, wishes=())])


class TimeTest(unittest.TestCase):
    def test_daylight(self):
        self.assertEqual(daylight(28.6, 77.2, NOON), 1.0)
        self.assertEqual(daylight(28.6, 77.2, NIGHT), 0.0)
        dusk = datetime(2026, 10, 25, 17, 45, tzinfo=IST)  # sunset in Delhi is about 17:35 in late October
        self.assertTrue(0 < daylight(28.6, 77.2, dusk) < 1)

    def test_opening_hours(self):
        sat_1am, mon_noon = datetime(2026, 10, 24, 1, 0), datetime(2026, 10, 26, 12, 0)
        self.assertTrue(is_open("24/7", sat_1am))
        self.assertTrue(is_open("Mo-Fr 09:00-18:00", mon_noon))
        self.assertFalse(is_open("Mo-Fr 09:00-18:00", sat_1am))
        self.assertTrue(is_open("Fr 22:00-02:00", sat_1am))  # Friday night runs past midnight
        self.assertFalse(is_open("Mo-Su 09:00-21:00; Mo off", mon_noon))
        self.assertTrue(is_open("09:00-13:00, 14:00-20:00", mon_noon))
        self.assertIsNone(is_open("sunrise-sunset", mon_noon))


class TileTest(unittest.TestCase):
    def setUp(self):
        self.calls = []

        def fake_fetch(s, w, n, e):
            self.calls.append((s, w))
            return fixture()  # every tile returns the same streets, so merging must drop duplicates

        self.dir = tempfile.mkdtemp()
        self.store = TileStore(self.dir, fetch=fake_fetch)

    def test_any_spot_is_fetched_once_and_merged(self):
        area = self.store.for_trip(A, B)
        self.assertEqual(len(area.edges), len(Area(fixture()).edges))
        n = len(self.calls)
        self.assertLess(n, len(os.listdir(self.dir)))  # missing tiles are fetched in blocks, not one by one
        self.store.for_trip(A, B)  # cached area
        self.assertEqual(len(self.calls), n)
        TileStore(self.dir, fetch=lambda *a: self.fail("tile should come from disk")).for_trip(A, B)

    def test_out_of_date_tiles_answer_at_once_even_when_map_servers_are_down(self):
        import time as t
        self.store.for_trip(A, B)
        old = t.time() - 30 * 86400  # older than TILE_MAX_AGE
        for f in os.listdir(self.dir):
            os.utime(os.path.join(self.dir, f), (old, old))
        tried = []
        def down(*box):
            tried.append(box)
            raise ConnectionError("Map data servers are busy")
        store = TileStore(self.dir, fetch=down)
        area = store.for_trip(A, B)  # the saved copy, not an error
        self.assertEqual(len(area.edges), len(Area(fixture()).edges))
        store.pool.shutdown(wait=True)
        self.assertTrue(tried)  # an update was tried after the trip was answered
        self.assertTrue(all(os.path.getmtime(os.path.join(self.dir, f)) == old for f in os.listdir(self.dir)))  # failed: copy kept

    def test_out_of_date_tiles_are_updated_after_the_trip(self):
        import time as t
        self.store.for_trip(A, B)
        old = t.time() - 30 * 86400
        for f in os.listdir(self.dir):
            os.utime(os.path.join(self.dir, f), (old, old))
        store = TileStore(self.dir, fetch=lambda *a: fixture())
        store.for_trip(A, B)
        store.pool.shutdown(wait=True)
        self.assertTrue(all(os.path.getmtime(os.path.join(self.dir, f)) > old for f in os.listdir(self.dir)))
        self.assertFalse(store.areas)  # rebuilt from the new copy next trip

    def test_prewarm_saves_busy_areas_so_trips_there_need_no_download(self):
        fails = [1]
        def flaky(*box):
            if fails:
                fails.pop()
                raise ConnectionError("Map data servers are busy")  # one block fails: skipped, the rest still load
            return fixture()
        store = TileStore(tempfile.mkdtemp(), fetch=flaky)
        self.assertGreater(store.prewarm([A, B], radius_m=400, pause=0), 0)
        store.prewarm([A, B], radius_m=400, pause=0)  # second pass fills the failed block
        self.assertEqual(store.prewarm([A, B], radius_m=400, pause=0), 0)  # all fresh: nothing to do
        TileStore(store.folder, fetch=lambda *a: self.fail("trip should come from disk")).for_trip(A, B)

    def test_route_anywhere(self):
        r = {x["kind"]: x for x in self.store.for_trip(A, B).routes(A, B, NIGHT)}
        self.assertGreater(r["safest"]["score"], r["fastest"]["score"])

    def test_weakest_stretch_gives_a_reason_besides_not_being_a_main_road(self):
        weak = [r["weakest"] for r in self.store.for_trip(A, B).routes(A, B, NIGHT) if r["weakest"] and r["weakest"]["why"] == "Main road"]
        self.assertTrue(weak)
        for w in weak:
            self.assertIn(w["also"], set(rating.LABELS.values()) - {"Main road"})

    def test_weakest_stretch_names_an_unnamed_street_by_kind(self):
        names = {r["weakest"]["name"] for r in self.store.for_trip(A, B).routes(A, B, NIGHT) if r["weakest"]}
        self.assertIn("an unnamed footpath", names)
        self.assertFalse({n for n in names if n in ("footway", "service")}, "a bare road type reads like a place name")
        from safety import UNNAMED
        self.assertEqual("an unnamed " + UNNAMED.get("road", "road road"), "an unnamed road")

    def test_too_far(self):
        with self.assertRaises(TooFar):
            self.store.for_trip(A, (28.5, 77.5))

    def test_longest_trip_fits_the_tile_cap(self):
        a, b = (28.4, 77.0), (28.72, 77.35)  # just under 50 km, diagonal
        self.assertLess(dist(a, b), MAX_TRIP_M)
        self.assertLessEqual(len(tiles_near(a, b, MAX_TRIP_PAD_M)), MAX_TILES)

    def test_tiles_follow_the_line(self):
        diag = tiles_near((28.0, 77.0), (28.1, 77.1), 800)
        box = (0.1 / TILE + 1) ** 2
        self.assertLess(len(diag), box * 0.7)  # a corridor, not the whole bounding box

    def test_no_streets(self):
        store = TileStore(tempfile.mkdtemp(), fetch=lambda *a: {"elements": []})
        with self.assertRaisesRegex(ValueError, "No walkable streets"):
            store.for_trip(A, B)

    def test_extra_source_adds_cameras_and_survives_failure(self):
        cam = lambda *a: {"elements": [node("mly1", (28.0001, 77.0015), man_made="surveillance")]}
        area = TileStore(self.dir, fetch=lambda *a: fixture(), extras={"mapillary": cam}).for_trip(A, B)
        self.assertTrue(any(e["near"]["cctv"] for e in area.edges))
        def down(*a):
            raise OSError("down")
        TileStore(tempfile.mkdtemp(), fetch=lambda *a: fixture(), extras={"mapillary": down}).for_trip(A, B)

    def test_report_reaches_cached_area(self):
        area = self.store.for_trip(A, B)
        self.store.add_report({"lat": 28.0005, "lon": 77.0015, "type": "harassment", "ts": time.time()})
        self.assertTrue(any(e["reports"] for e in area.edges))


class NoGuessingTest(unittest.TestCase):
    def test_unknown_lighting_and_hours_are_left_out(self):
        els = [way(1, [1, 2], [A, B], highway="residential"), node(5, (28.0001, 77.0015), shop="bakery")]
        area = Area({"elements": els})
        feats = rating.factors(area, area.edges[0], NIGHT, 0)
        self.assertIsNone(feats["lighting"])  # no lit tag and no lamps: unknown, not guessed
        self.assertIsNone(feats["activity"])  # a shop with no published hours: unknown, not assumed open
        main = Area({"elements": [way(1, [1, 2], [A, B], highway="primary"), els[1]]})
        self.assertEqual(rating.factors(main, main.edges[0], NIGHT, 0)["activity"]["sources"], ["Main road (OpenStreetMap)"])
        r = area.routes(A, B, NIGHT)[0]
        self.assertIsNone(r["factors"]["Lighting"])
        self.assertEqual(r["confidence_level"], "none")  # only the street map is known: not rated
        self.assertEqual(r["unrated_pct"], 100)
        self.assertIn("No lighting data for 100%", r["reasons"])

    def test_unrated_streets_get_no_credit_in_routing(self):
        self.assertEqual(rating.credit(90, 0.2), 0)
        self.assertLess(rating.credit(90, 0.5), rating.credit(90, 0.8))
        self.assertEqual(rating.credit(90, 0.8), 90)


    def test_mostly_unrated_route_is_not_safest(self):
        m = (28.0, 77.0004)
        els = [way(1, [1, 5], [A, m], highway="secondary", lit="yes"),
               way(2, [5, 2], [m, B], highway="footway"),  # no lighting data, a shop with no hours: not rated
               node(50, (28.0001, 77.002), shop="kiosk"),
               way(3, [1, 10, 11, 12, 13, 2], NORTH, highway="residential", lit="yes")]
        for i, ((a1, o1), (a2, o2)) in enumerate(zip(NORTH, NORTH[1:])):
            els.append(node(200 + i, ((a1 + a2) / 2 + 0.0004, (o1 + o2) / 2), shop="convenience", opening_hours="Mo-Su 08:00-21:00"))
        safest = Area({"elements": els}).routes(A, B, NIGHT)[0]
        self.assertEqual(safest["unrated_pct"], 0)  # the measured street, not the 87% unknown shortcut

    def test_closing_time_counts_to_the_minute(self):
        els = fixture()
        for el in els["elements"]:
            if el["tags"].get("opening_hours") == "Mo-Su 08:00-23:00":
                el["tags"]["opening_hours"] = "Mo-Su 08:00-22:30"
        late = NIGHT.replace(minute=45)
        fresh = Area(els).routes(A, B, late)[0]["score"]
        warm = Area(els)
        warm.routes(A, B, NIGHT)  # 22:00, shops still open
        self.assertEqual(warm.routes(A, B, late)[0]["score"], fresh)


class EvidenceTest(unittest.TestCase):
    def setUp(self):
        self.els = [way(1, [1, 2], [A, B], highway="residential"), node(9, (28.01, 77.01), amenity="police")]

    def rate(self, area, when=NIGHT):
        return rating.rate(area, area.edges[0], when, 0)

    def test_observations_count_as_measured_data(self):
        bare = self.rate(Area({"elements": self.els}))
        seen = Area({"elements": self.els}, reports=[
            {"lat": 28.0, "lon": 77.0015, "type": "lights_on", "ts": NIGHT.timestamp(), "hour": 22, "weekday": 6},
            {"lat": 28.0, "lon": 77.0015, "type": "people_around", "ts": NIGHT.timestamp(), "hour": 22, "weekday": 6}])
        score, conf, feats = self.rate(seen)
        self.assertGreater(conf, bare[1])
        self.assertGreaterEqual(conf, rating.MIN_CONFIDENCE)
        self.assertEqual(feats["lighting"]["value"], 1.0)
        self.assertEqual(feats["activity"]["sources"], ["Reports from people walking here"])
        late = self.rate(seen, LATE)[2]["activity"]  # people seen at 10 pm say nothing about 2 am
        self.assertIsNone(late)  # and with no shop mapped anywhere near, nothing else says the street is empty

    def test_night_lights_are_weak_lighting_evidence(self):
        px = node("nl", (28.0, 77.0015), nightlight="0.80")  # in the street's 500 m pixel
        feats = self.rate(Area({"elements": self.els + [px]}))[2]
        self.assertEqual(feats["lighting"]["quality"], rating.QUALITY["nightlight"])
        self.assertAlmostEqual(feats["lighting"]["value"], 0.8)
        self.assertIsNone(feats["lighting"]["street"])  # a bright area doesn't make this street count as lit

    def test_timetable_says_if_a_stop_is_served_now(self):
        deps = [[0] * 24 for _ in range(7)]
        deps[6][22] = 6  # six buses on Sunday at 10 pm
        stop = {"lat": 28.0003, "lon": 77.0015, "name": "Market", "deps": deps}
        area = Area({"elements": self.els}, stops=[stop])
        self.assertEqual(self.rate(area)[2]["activity"]["value"], 1.0)
        self.assertEqual(self.rate(area, LATE)[2]["activity"]["value"], 0.0)  # stop exists but nothing runs at 2 am

    def test_gtfs_feed(self):
        import gtfs, zipfile
        path = os.path.join(tempfile.mkdtemp(), "feed.zip")
        with zipfile.ZipFile(path, "w") as z:
            z.writestr("stops.txt", "stop_id,stop_name,stop_lat,stop_lon\nS1,Market,28.0003,77.0015\nS2,Unused,28.1,77.1\n")
            z.writestr("calendar.txt", "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday\nWK,1,1,1,1,1,0,0\n")
            z.writestr("trips.txt", "route_id,service_id,trip_id\nR,WK,T1\nR,WK,T2\n")
            z.writestr("stop_times.txt", "trip_id,arrival_time,departure_time,stop_id,stop_sequence\nT1,22:10:00,22:10:00,S1,1\nT2,24:30:00,24:30:00,S1,1\n")
        stops = gtfs.read_feed(path)
        self.assertEqual(len(stops), 1)
        self.assertEqual(stops[0]["deps"][0][22], 1)  # Monday 22:00
        self.assertEqual(stops[0]["deps"][5][0], 1)  # Friday's 24:30 trip runs at 00:30 on Saturday
        self.assertEqual(stops[0]["deps"][6][22], 0)  # no weekend service
        self.assertEqual(gtfs.load(os.path.dirname(path)), stops)  # and again from the cache

    def test_png_decoder(self):
        import struct, zlib
        rows = [[(10, 20, 30), (200, 100, 50)], [(0, 0, 0), (255, 255, 255)]]
        raw = b"".join(b"\x00" + bytes(v for p in r for v in p) for r in rows)
        chunk = lambda k, d: struct.pack(">I", len(d)) + k + d + struct.pack(">I", zlib.crc32(k + d))
        png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 2, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
        self.assertEqual(png_pixels(png), rows)

    def test_nothing_mapped_nearby_is_unknown_not_bad(self):
        bare = Area({"elements": [way(1, [1, 2], [A, B], highway="residential")]})
        self.assertIsNone(rating.factors(bare, bare.edges[0], NIGHT, 0)["activity"])  # no shop within 500 m: unmapped, not empty
        mapped = Area({"elements": [way(1, [1, 2], [A, B], highway="residential"),
                                    node(5, (28.003, 77.0015), shop="bakery", opening_hours="Mo-Su 08:00-20:00")]})
        activity = rating.factors(mapped, mapped.edges[0], NIGHT, 0)["activity"]
        self.assertEqual((activity["value"], activity["sources"]), (0.0, ["No shops or services mapped nearby"]))  # mapped 330 m away


class LightReportTest(unittest.TestCase):
    def lighting(self, *reports):
        area = Area({"elements": [way(1, [1, 2], [A, B], highway="primary", lit="yes")]})
        for kind, seen in reports:
            area.add_report({"lat": 28.0, "lon": 77.0015, "ts": seen.timestamp(), "type": kind})
        return rating.factors(area, area.edges[0], NIGHT, 0)["lighting"]["value"]

    def test_light_reports_count_only_after_dark(self):
        night = datetime.now(IST).replace(hour=23)
        if night > datetime.now(IST):
            night -= timedelta(days=1)
        self.assertLess(self.lighting(("broken_light", night)), 0.5)  # seen dark at night outweighs the map's lit=yes
        self.assertEqual(self.lighting(("broken_light", night.replace(hour=13))), 1.0)  # nobody can see it in daylight

    def test_old_mapillary_objects_dropped(self):
        from tiles import seen_years_ago
        self.assertAlmostEqual(seen_years_ago((time.time() - 2 * 365.25 * 86400) * 1000), 2, places=2)
        self.assertGreater(seen_years_ago("2016-05-01T10:00:00Z"), 5)
        self.assertIsNone(seen_years_ago(None))


class AuditTest(unittest.TestCase):
    def test_scores_compared_with_field_audits(self):
        from validate import score_audits, spearman, summary
        self.assertAlmostEqual(spearman([1, 2, 3, 4], [10, 20, 30, 40]), 1.0)
        self.assertAlmostEqual(spearman([1, 2, 3, 4], [4, 3, 2, 1]), -1.0)
        self.assertAlmostEqual(spearman([1, 1, 2], [5, 5, 9]), 1.0)  # ties share a rank
        store = TileStore(tempfile.mkdtemp(), fetch=lambda *a: fixture())
        rows = [{"lat": "28.0005", "lon": "77.0015", "when": NIGHT.isoformat(), "safety": "4", "lit": "yes"},  # lit market road
                {"lat": "28.0", "lon": "77.0015", "when": NIGHT.isoformat(), "safety": "1", "lit": "no"},  # dark footway
                {"lat": "28.0005", "lon": "77.0025", "when": NIGHT.isoformat(), "safety": "5", "lit": ""}]
        scored = score_audits(rows, store)
        self.assertEqual([r["model_lit"] for r in scored[:2]], ["yes", "no"])
        s = summary(scored)
        self.assertEqual((s["lighting_checked"], s["lighting_agree"], s["enough"]), (2, 2, False))
        self.assertGreater(s["spearman"], 0)


class OpenDataTest(unittest.TestCase):
    def test_overture_categories(self):
        self.assertEqual(classify({"overture": "pharmacy_and_drug_store"}), "haven")
        self.assertEqual(classify({"overture": "bar"}), "nightlife")
        self.assertEqual(classify({"overture": "barber"}), "place")
        self.assertEqual(classify({"overture": "train_station"}), "transit")
        self.assertEqual(classify({"overture": "gas_station"}), "haven")
        self.assertEqual(classify({"overture": "fire_station"}), "haven")
        self.assertEqual(classify({"overture": "ev_charging_station"}), "place")
        self.assertEqual(classify({"overture": "animal_hospital"}), "place")
        self.assertEqual(classify({"overture": "sports_bar"}), "nightlife")

    def test_two_junctions_near_one_point_both_kept(self):
        import struct
        import tiles
        pts = [(77.0, 28.0), (77.001, 28.0), (77.002, 28.0)]
        wkb = struct.pack("<BII", 1, 2, len(pts)) + b"".join(struct.pack("<dd", *p) for p in pts)
        row = {"id": "s1", "geometry": wkb, "class": "residential", "subclass": None, "names": None, "road_flags": None,
               "sources": None, "connectors": [{"connector_id": "c0", "at": 0}, {"connector_id": "c1", "at": 0.5},
                                               {"connector_id": "c2", "at": 0.501}, {"connector_id": "c3", "at": 1}]}
        real = tiles._overture
        tiles._overture = lambda *a, **k: [row]
        try:
            nodes = tiles.overture_roads(0, 0, 1, 1)["elements"][0]["nodes"]
        finally:
            tiles._overture = real
        self.assertEqual(nodes, ["c0", "c1", "c2", "c3"])  # the 4th junction gets its own point instead of replacing one

    def test_overture_one_way_streets_stay_one_way(self):
        import struct
        import tiles
        pts = [(77.0, 28.0), (77.001, 28.0)]
        wkb = struct.pack("<BII", 1, 2, len(pts)) + b"".join(struct.pack("<dd", *p) for p in pts)
        rule = lambda heading, mode=None, between=None: {"access_type": "denied", "between": between,
                                                        "when": {"heading": heading, "mode": mode}}
        cases = {"back": [rule("backward")], "fwd": [rule("forward")], "cars": [rule("backward", ["motor_vehicle"])],
                 "part": [rule("backward", None, [0.2, 0.4])], "foot": [rule(None, ["foot"])], "none": None}
        rows = [{"id": k, "geometry": wkb, "class": "residential", "subclass": None, "names": None, "road_flags": None,
                 "sources": None, "connectors": [], "access_restrictions": v} for k, v in cases.items()]
        real = tiles._overture
        tiles._overture = lambda *a, **k: rows
        try:
            tags = {el["id"][3:]: el["tags"] for el in tiles.overture_roads(0, 0, 1, 1)["elements"]}
        finally:
            tiles._overture = real
        self.assertEqual(tags["back"].get("oneway"), "yes")
        self.assertEqual(tags["fwd"].get("oneway"), "-1")
        self.assertEqual((tags["cars"].get("oneway"), tags["cars"].get("oneway:bicycle")), ("yes", "no"))
        for k in ("part", "foot", "none"):  # part of a segment, walking rules or no rules: not a one-way street
            self.assertNotIn("oneway", tags[k])

    def test_buildings_overlook_street(self):
        els = fixture()["elements"] + [node(f"b{k}", (28.0004, 77.0005 + k * 0.0001), building="yes") for k in range(20)]
        area = Area({"elements": els})
        feats = lambda a: rating.factors(a, a.edges[1], NIGHT, 0)["frontage"]
        self.assertNotIn("Building footprints", feats(Area(fixture()))["sources"])  # no footprints loaded: unknown, not zero
        self.assertIn("Building footprints", feats(area)["sources"])
        self.assertGreaterEqual(feats(area)["value"], feats(Area(fixture()))["value"])

    def test_slow_source_is_fetched_in_background(self):
        d = tempfile.mkdtemp()
        b = lambda *a: {"elements": [node("b1", (28.0004, 77.0005), building="yes")]}
        store = TileStore(d, fetch=lambda *a: fixture(), extras={"buildings": b}, background={"buildings"})
        store.for_trip(A, B)
        store.pool.shutdown(wait=True)
        self.assertTrue(store.for_trip(A, B).building_cells)


    def test_fast_roads_with_osm_detail_later(self):
        roads = lambda *a: overture_fixture()
        osm_calls, release = [], threading.Event()
        def osm(*a):
            release.wait(5)  # hold the background fetch until the first area is checked, or the test races it
            osm_calls.append(a)
            return fixture()
        store = TileStore(tempfile.mkdtemp(), fetch=osm, roads=roads)
        first = store.for_trip(A, B)
        self.assertEqual(len(first.edges), len(Area(fixture()).edges))
        self.assertFalse(first.pois)  # OSM detail is still loading
        release.set()
        store.pool.shutdown(wait=True)
        self.assertTrue(osm_calls)
        later = store.for_trip(A, B)
        self.assertEqual(len(later.edges), len(Area(fixture()).edges))  # OSM ways lend tags, not duplicate streets
        self.assertTrue(later.pois)
        self.assertEqual([e["lit"] for e in later.edges if e["highway"] == "footway"], ["no"])
        self.assertIn("surroundings", first.edges[1]["unloaded"])  # parks and wasteland not loaded yet: unknown, not safe
        self.assertNotIn("surroundings", later.edges[1]["unloaded"])

    def test_overpass_answers_when_overture_is_down(self):
        def roads(*a):
            raise OSError("S3 unreachable")
        store = TileStore(tempfile.mkdtemp(), fetch=lambda *a: fixture(), roads=roads)
        area = store.for_trip(A, B)
        self.assertEqual(len(area.edges), len(Area(fixture()).edges))
        self.assertTrue(area.pois)
        self.assertFalse(store.areas)  # not cached, so Overture is tried again next trip

    def test_buildings_not_loaded_here_are_unknown(self):
        els = fixture()["elements"] + [node("b1", (28.0004, 77.0005), building="yes")]
        area = Area({"elements": els}, unloaded={"overlooked": [(27, 76, 29, 78)]})
        self.assertIn("overlooked", area.edges[1]["unloaded"])
        self.assertNotIn("Building footprints", rating.factors(area, area.edges[1], NIGHT, 0)["frontage"]["sources"])

    def test_area_built_during_background_write_is_not_cached(self):
        import tiles
        store = TileStore(tempfile.mkdtemp(), fetch=lambda *a: fixture())
        real = tiles.Area
        def racing(*a):
            store.version += 1  # a background fetch lands while the area is being built
            return real(*a)
        tiles.Area = racing
        try:
            store.for_trip(A, B)
        finally:
            tiles.Area = real
        self.assertFalse(store.areas)


class ImportTest(unittest.TestCase):
    def test_imported_tiles_are_used_without_fetching(self):
        d = tempfile.mkdtemp()
        from tiles import write_tiles
        tiles = tiles_near(A, B, 400)
        write_tiles(d, fixture()["elements"], tiles)
        with open(os.path.join(d, "extract.json"), "w") as f:
            import json
            json.dump({"tiles": sorted(tiles)}, f)
        fail = lambda *a: self.fail("imported tiles must not be fetched")
        area = TileStore(d, fetch=fail, roads=fail).for_trip(A, B)
        self.assertEqual(len(area.edges), len(Area(fixture()).edges))

    def test_trip_half_inside_the_import_keeps_its_streets(self):
        import json
        from tiles import write_tiles
        d = tempfile.mkdtemp()
        tiles = sorted(tiles_near(A, B, 400))
        write_tiles(d, fixture()["elements"], tiles[:1])
        with open(os.path.join(d, "extract.json"), "w") as f:
            json.dump({"tiles": tiles[:1]}, f)
        asked = []
        def roads(*box):
            asked.append(box)
            return overture_fixture()
        def overpass_down(*a):
            raise ConnectionError("Map data servers are busy")
        store = TileStore(d, fetch=overpass_down, roads=roads)
        area = store.for_trip(A, B)
        store.pool.shutdown(wait=True)
        self.assertTrue(asked)  # the tiles outside the import come from Overture, not the slow Overpass
        self.assertEqual(len(area.edges), len(Area(fixture()).edges))  # one connected street network, no duplicates

    def test_import_matches_overpass_selection(self):
        import import_osm
        self.assertEqual(import_osm.wanted({"highway": "residential"}), "road")
        self.assertIsNone(import_osm.wanted({"highway": "residential", "access": "private"}))
        self.assertEqual(import_osm.wanted({"highway": "street_lamp"}), "poi")
        self.assertEqual(import_osm.wanted({"amenity": "police"}), "poi")
        self.assertEqual(import_osm.wanted({"landuse": "construction"}), "zone")
        self.assertIsNone(import_osm.wanted({"landuse": "residential"}))
        self.assertEqual(import_osm.wanted({"highway": "crossing"}), "poi")
        self.assertEqual(import_osm.wanted({"building": "guardhouse"}), "poi")
        self.assertEqual(import_osm.wanted({"emergency": "phone"}), "poi")
        self.assertEqual(import_osm.wanted({"amenity": "fire_station"}), "poi")
        self.assertEqual(import_osm.wanted({"building": "yes"}), "building")

    def test_offline_search(self):
        import import_osm
        path = os.path.join(tempfile.mkdtemp(), "search.db")
        names = [("IILM University", "university", 28.47, 77.50), ("Knowledge Park Road", "street", 28.47, 77.49),
                 ("Knowledge Park Road", "street", 28.4701, 77.4901), ("Park Plaza", "hotel", 28.6, 77.2)]
        self.assertEqual(import_osm.write_search(path, names), 3)  # one row per street name per area
        hits = import_osm.search(path, "park", near=(28.47, 77.5))
        self.assertEqual([h["name"] for h in hits], ["Park Plaza", "Knowledge Park Road"])  # names starting with it first
        self.assertEqual(import_osm.search(path, "iilm")[0]["kind"], "university")

    def test_imported_building_counts(self):
        counted = node("b1", (28.0004, 77.0005), building="yes", building_count="25")
        area = Area({"elements": fixture()["elements"] + [counted]})
        self.assertEqual(sum(area.building_cells.values()), 25)
        overture = node("ovb1", (28.0004, 77.0005), building="yes")
        area = Area({"elements": fixture()["elements"] + [counted, overture]})
        self.assertEqual(sum(area.building_cells.values()), 1)  # Overture includes OSM, so never both
        shop = node(7, (28.0004, 77.0006), building="yes", shop="bakery")
        area = Area({"elements": fixture()["elements"] + [counted, shop]})
        self.assertEqual(sum(area.building_cells.values()), 25)  # a shop mapped as a building is a shop
        self.assertEqual(classify(shop["tags"]), "place")


    @unittest.skipUnless(__import__("importlib.util").util.find_spec("osmium"), "pip install osmium")
    def test_import_end_to_end(self):
        import json
        import import_osm
        d = tempfile.mkdtemp()
        nodes = {1: A, 2: B, 3: (28.0004, 77.0010), 4: (28.0004, 77.0012), 5: (28.0006, 77.0012), 6: (28.0006, 77.0010),
                 7: (28.0, 77.0015)}
        xml = ['<osm version="0.6">'] + [f'<node id="{i}" version="1" lat="{a}" lon="{b}"/>' for i, (a, b) in nodes.items() if i != 7]
        xml += ['<node id="7" version="1" lat="28.0000" lon="77.0015"><tag k="highway" v="crossing"/></node>',
                '<way id="1" version="1"><nd ref="1"/><nd ref="2"/><tag k="highway" v="primary"/><tag k="name" v="Knowledge Park Road"/>'
                '<tag k="lanes" v="4"/></way>',
                '<way id="2" version="1"><nd ref="3"/><nd ref="4"/><nd ref="5"/><nd ref="6"/><nd ref="3"/><tag k="building" v="yes"/></way>',
                '</osm>']
        src = os.path.join(d, "tiny.osm")
        with open(src, "w") as f:
            f.write("".join(xml))
        import_osm.DATA = d
        import_osm.main([src, "--bbox", "27.995,76.995,28.005,77.005"])
        folder = os.path.join(d, "tiles")
        with open(os.path.join(folder, "extract.json")) as f:
            self.assertEqual(json.load(f)["sources"], [src])
        area = TileStore(folder, fetch=lambda *a: self.fail("imported tiles must not be fetched")).for_trip(A, B)
        self.assertEqual(area.edges[0]["lanes"], 4)
        self.assertEqual(sum(area.building_cells.values()), 1)
        self.assertTrue(area.edges[0]["near"]["crossing"])
        self.assertEqual(import_osm.search(os.path.join(folder, "search.db"), "knowledge")[0]["kind"], "street")


class CollectionTest(unittest.TestCase):
    """Data Raasta collects that SafeRoute now uses: road detail, official lists, and one vote per person."""
    def walk(self, **tags):
        area = Area({"elements": [way(1, [1, 2, 3], [A, (28.0, 77.0015), B], highway="primary", **tags)]})
        return rating.factors(area, area.edges[0], NOON, 1)["walkability"]["value"]

    def test_road_detail(self):
        plain = self.walk()
        self.assertLess(self.walk(lanes="4"), plain)
        self.assertLess(self.walk(maxspeed="60 km/h"), plain)
        self.assertGreater(self.walk(lanes="4", sidewalk="both"), self.walk(lanes="4"))
        self.assertLess(self.walk(surface="dirt"), plain)

    def test_main_road_helps_a_little(self):
        shop = node(5, (28.003, 77.0015), shop="bakery")  # shops are mapped around here, just not on this street
        at = lambda hw: rating.factors(a := Area({"elements": [way(1, [1, 2], [A, B], highway=hw), shop]}), a.edges[0], LATE, 0)["activity"]
        self.assertGreater(at("primary")["value"], at("residential")["value"])
        # activity is judged against the road type: no shops on a main road is not "deserted", but all that is known
        # is that traffic passes, so it stays weak evidence and is marked as an estimate
        self.assertEqual(at("primary")["quality"], rating.QUALITY["main_road"])
        self.assertTrue(rating.estimated(at("primary")))
        self.assertFalse(rating.estimated(at("residential")))

    def test_guards_and_emergency_phones(self):
        els = [way(1, [1, 2], [A, B], highway="residential")]
        none = Area({"elements": els})
        guarded = Area({"elements": els + [node(5, (28.0002, 77.0015), building="guardhouse"),
                                           node(6, (28.0003, 77.0015), emergency="phone")]})
        self.assertIsNone(rating.factors(none, none.edges[0], NIGHT, 0)["security"])
        self.assertEqual(rating.factors(guarded, guarded.edges[0], NIGHT, 0)["security"]["value"], 0.5)
        self.assertEqual(classify({"amenity": "fire_station"}), "haven")

    def test_one_vote_per_person(self):
        r = lambda by, t=0: {"lat": 28.0, "lon": 77.0015, "type": "felt_unsafe", "ts": NIGHT.timestamp() - t, "hour": 22,
                             "weekday": 6, "by": by}
        area = lambda reps: Area({"elements": fixture()["elements"]}, reports=reps)
        score = lambda reps: rating.rate(a := area(reps), a.edges[0], NIGHT, 0, now=NIGHT.timestamp())[0]
        self.assertEqual(score([r("x"), r("x", 60), r("x", 120)]), score([r("x")]))
        self.assertLess(score([r("x"), r("y")]), score([r("x")]))

    def test_layers_are_loaded_and_reloaded(self):
        d, layers = tempfile.mkdtemp(), tempfile.mkdtemp()
        store = TileStore(d, fetch=lambda *a: fixture(), layers=layers)
        footway = lambda: next(e for e in store.for_trip(A, B).edges if e["highway"] == "footway")
        before = len(footway()["near"]["lamp"])
        with open(os.path.join(layers, "streetlights.csv"), "w") as f:
            f.write("lat,lon,name\n28.0001,77.0015,Pole 17\n")
        with open(os.path.join(layers, "blackspots.csv"), "w") as f:
            f.write("lat,lon\n28.0,77.0015\nbad,row\n")
        e = footway()
        self.assertEqual(len(e["near"]["lamp"]), before + 1)
        area = store.for_trip(A, B)
        self.assertIn("streetlights.csv (official list)", rating.factors(area, e, NIGHT, 0)["lighting"]["sources"][-1])
        self.assertTrue(e["near"]["blackspot"])

    def test_waterlogging_only_when_raining(self):
        els = [way(1, [1, 2], [A, B], highway="residential"), node(5, (28.0, 77.0015), hazard="waterlogging")]
        area = Area({"elements": els})
        dry, wet = (rating.rate(area, area.edges[0], NOON, 1, rain)[0] for rain in (False, True))
        self.assertEqual(dry - wet, 20)

    def test_reports_database(self):
        from reports import Reports
        d = tempfile.mkdtemp()
        with open(os.path.join(d, "reports.json"), "w") as f:
            f.write('[{"lat": 28.0, "lon": 77.0, "type": "deserted", "ts": 1000, "hour": 22, "weekday": 6}]')
        db = Reports(os.path.join(d, "reports.db"))
        self.assertEqual([r["type"] for r in db.all()], ["deserted"])  # old reports carried over
        sent = [db.add(28.0, 77.0, "dogs", "1.2.3.4") for _ in range(11)]
        self.assertIsNone(sent[-1])  # ten an hour
        with open(os.path.join(d, "reports.db"), "rb") as f:
            self.assertNotIn(b"1.2.3.4", f.read())
        self.assertEqual(len({r["by"] for r in db.all() if r["by"]}), 1)


class ReportSenderTest(unittest.TestCase):
    def test_each_phone_counts_once_and_keeps_its_own_hour(self):
        from reports import Reports
        db = Reports(os.path.join(tempfile.mkdtemp(), "reports.db"))
        seen = datetime(2026, 10, 25, 22, 10, tzinfo=IST)  # a server on UTC would call this 16:40
        r = db.add(28.0, 77.0, "deserted", "phone-a", seen)
        self.assertEqual((r["hour"], r["weekday"]), (22, 6))
        db.add(28.0, 77.0, "deserted", "phone-b", seen)  # same network address, another phone
        self.assertEqual(len(rating.votes(db.all())), 2)
        for _ in range(9):
            db.add(28.0, 77.0, "deserted", "phone-a", seen)
        self.assertIsNone(db.add(28.0, 77.0, "deserted", "phone-a", seen))  # 10 an hour per phone


class CrimeContextTest(unittest.TestCase):
    HEADER = ("id,year,state_name,state_code,district_name,district_code,registration_circles,murder_with_rape_gang_rape,dowry_deaths,abetment_to_suicide_of_women,miscarriage,acid_attack,attempt_to_acid_attack,cruelty_by_husband_or_his_relatives,kidnapping_and_abduction,kidnapping_abduction_in_order_to_murder,kidnapping_for_ransom,kidnp_and_abductn_of_women_above_18_for_marrg,kidnp_and_abductn_of_girls_below_18_for_marrg,procuration_of_minor_girls,importation_of_girls_from_foreign,kidnapping_and_abduction_of_women_others,human_trafficking,selling_of_minor_girls,buying_of_minor_girls,rape_women_above_18,rape_girls_below_18,attempt_to_commit_rape_above_18,attempt_to_commit_rape_girls_below_18,assault_on_womenabove_18,assault_on_women_below_18,insult_to_the_modesty_of_women_above_18,insult_to_the_modesty_of_women_below_18,dowry_prohibition,procuring_inducing_children_for_the_sake_of_prostitution,detaining_a_prsn_in_premises_where_prost_is_carried,prostitution_in_or_in_the_vicinity_of_public_places,seducing_or_soliciting_for_purpose_of_prostitution,other_sections_under_itp_act,protection_of_women_from_domestic_violence,publshng_or_transmitting_of_sexually_explicit_mtrl,other_women_centric_cyber_crimes,child_rape,sexual_assault_of_children,child_sexual_harassment,use_of_child_for_pornography,offences_of_pocso_act,pocso_act_unnatural_offences,indecent_representation_of_women")
    ROWS = [  # real rows from the NCRB table (India Data Portal), the last one repeated as the second table would
        "5313,2022,Uttar Pradesh,09,Gautam Buddha Nagar,144,Gautambudh Nagar,0,32,0,0,1,0,293,181,9,,209,0,0,0,0,0,0,0,29,29,2,0,79,0,2,0,0,0.0,0.0,0.0,0.0,0,0,0.0,0,53,20,1,0,0,0,0",
        "5077,2022,Delhi,07,South East,670,South-East,0,10,3,0,0,1,354,341,0,,0,0,0,0,6,0,0,0,121,4,0,0,205,0,56,0,7,3.0,0.0,0.0,0.0,0,0,36.0,0,90,46,1,0,0,0,0",
        "5246,2021,Haryana,06,Gurugram,062,Irrigation Andpower,0,0,0,0,0,0,0,0,0,,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0.0,0.0,0.0,0.0,0,0,0.0,0,0,0,0,0,0,0,0",
        "5077,2022,Delhi,07,South East,670,South-East,0,10,3,0,0,1,354,341,0,,0,0,0,0,6,0,0,0,121,4,0,0,205,0,56,0,7,3.0,0.0,0.0,0.0,0,0,36.0,0,90,46,1,0,0,0,0",
    ]

    def test_counts_and_lookup(self):
        import csv, io, crime
        got = crime.counts(csv.DictReader(io.StringIO("\n".join([self.HEADER] + self.ROWS))))
        self.assertEqual(got[crime.key("Gautam Buddha Nagar")]["2022"], {"assault": 79, "insult": 2})
        self.assertEqual(got[crime.key("South East Delhi")]["2022"], {"assault": 205, "insult": 56})  # counted once
        square = {"type": "Polygon", "coordinates": [[[77.4, 28.4], [77.6, 28.4], [77.6, 28.6], [77.4, 28.6], [77.4, 28.4]]]}
        data = {"source": "test", "districts": [{"name": "Gautam Buddha Nagar", "shape": square, "years": got["gautambuddhanagar"]}]}
        area = crime.around(data, [(28.4741, 77.4998)])
        self.assertEqual((area[0]["district"], area[0]["year"], area[0]["assault"], area[0]["previous"]), ("Gautam Buddha Nagar", 2022, 79, None))
        self.assertEqual(crime.around(data, [(28.63, 77.22)]), [])
        self.assertEqual(crime.around(None, [(28.47, 77.5)]), [])
        trip = [(28.63, 77.22)] * 30 + [(28.45, 77.45)]  # starts outside, ends inside: the last point is always checked
        self.assertEqual([x["district"] for x in crime.around(data, crime.along(trip))], ["Gautam Buddha Nagar"])
        new = csv.DictReader(io.StringIO("year,state_name,registration_circles,assault_outrage_modesty_women,sexual_harassment_women,"
                                         "assault_criminal_force_disrobe_women,voyeurism_women,stalking_women,insult_modesty_women,rape_women\n"
                                         "2024,Delhi,Central,22,14,13,4,4,19,78"))  # the 2024 table's column names, Central Delhi's real row
        self.assertEqual(crime.counts(new)["central"]["2024"], {"assault": 57, "insult": 19})


class FlyoverTest(unittest.TestCase):
    """A walking route must never run along a flyover deck; the service road beside it stays walkable."""

    def els(self, **deck_tags):
        return [way(1, [1, 2], [A, B], highway="trunk", bridge="yes", layer="1", name="Flyover", **deck_tags),
                way(2, [1, 10, 11, 12, 13, 2], NORTH, highway="service", name="Service Road")]

    def test_walk_avoids_the_deck_but_a_car_may_use_it(self):
        area = Area({"elements": self.els()})
        self.assertTrue(all(r["length_m"] > 350 for r in area.routes(A, B, NIGHT)))  # every walking route takes the service road
        self.assertLess(area.routes(A, B, NIGHT, mode="car")[0]["length_m"], 300)
        deck = next(e for e in area.edges if e["name"] == "Flyover")
        self.assertTrue(deck["flyover_deck"])
        self.assertIsNone(deck["modes"]["walk"])

    def test_deck_with_a_mapped_footpath_or_foot_access_stays_walkable(self):
        for tags in ({"sidewalk": "both"}, {"sidewalk": "left"}, {"foot": "yes"}):
            area = Area({"elements": self.els(**tags)})
            self.assertLess(min(r["length_m"] for r in area.routes(A, B, NIGHT)), 300, tags)

    def test_short_bridge_over_a_drain_and_footbridges_stay_walkable(self):
        near = (28.0, 77.0005)  # about 50 m
        els = [way(1, [1, 2], [A, near], highway="primary", bridge="yes")]
        self.assertEqual(Area({"elements": els}).routes(A, near, NIGHT)[0]["mode"], "walk")
        fob = [way(1, [1, 2], [A, B], highway="footway", bridge="yes", layer="1")]
        self.assertLess(Area({"elements": fob}).routes(A, B, NIGHT)[0]["length_m"], 300)

    def test_only_a_deck_is_a_clear_error_not_a_route_over_it(self):
        with self.assertRaises(ValueError):
            Area({"elements": [self.els()[0]]}).routes(A, B, NIGHT)

    def test_overture_deck_takes_the_bridge_tag_from_osm(self):
        els = self.els()
        ov = [{**el, "id": f"ovr{el['id']}", "tags": {"highway": el["tags"]["highway"], "overture_road": "yes", "osm_way": el["id"]}}
              for el in els]
        area = Area({"elements": els + ov})
        self.assertTrue(all(r["length_m"] > 350 for r in area.routes(A, B, NIGHT)))


class MainRoadTest(unittest.TestCase):
    """Walking prefers main roads (Nitin, 12 Nov 2026): a main road beats a lit back street, by day and at night."""

    def test_safest_takes_the_main_road_over_a_lit_lane(self):
        els = fixture()["elements"]
        els[0] = way(1, [1, 2], [A, B], highway="primary", name="Main Road")  # the direct way is now a main road, no lit tag
        els[1] = way(2, [1, 10, 11, 12, 13, 2], NORTH, highway="residential", name="Back Lane", lit="yes")
        area = Area({"elements": els})
        for when in (NIGHT, NOON):
            safest = next(r for r in area.routes(A, B, when) if r["kind"] == "safest")
            self.assertLess(safest["length_m"], 300, when)  # along the main road, not the lit lane
            self.assertIn("Main road", safest["factors"])

    def test_bikes_and_cars_prefer_main_roads_too(self):
        # changed 22 Nov 2026: cars and bikes used to ignore road type (weight 0), so car routes zig-zagged through
        # colony lanes off Aurobindo Marg; Nitin's main-road rule now holds for every mode
        for mode in ("bike", "car"):
            for light in (0.0, 1.0):
                w = rating.weights(light, mode)
                self.assertAlmostEqual(sum(w.values()), 100)
                self.assertEqual(max(w, key=w.get), "main_road", (mode, light))
        night = rating.weights(0.0)
        self.assertAlmostEqual(sum(night.values()), 100)
        self.assertGreater(night["main_road"], 5 * night["lighting"])


class CarMainRoadTest(unittest.TestCase):
    """22 Nov 2026: a car route left Aurobindo Marg for a zig-zag through colony lanes, because car mode ignored road type
    and a lane with nothing measured on it outscored a main road with weak evidence. The main road must win in a car too."""

    def test_main_road_outscores_a_colony_lane_with_the_same_surroundings(self):
        # two parallel streets 110 m apart with the same buildings and police station around them
        els = [way(1, [1, 2], [A, (28.0, 77.003)], highway="trunk", name="Aurobindo Marg"),
               way(2, [3, 4], [(28.001, 77.0), (28.001, 77.003)], highway="residential"),
               node(50, (28.0005, 77.0015), amenity="police", name="Thana")]
        els += [node(f"b{i}", (27.9995 + 0.0005 * (i % 5), 77.0 + 0.0003 * (i // 5)), building="yes") for i in range(50)]
        area = Area({"elements": els})
        for mode in ("car", "bike", "walk"):
            for when, light in ((NIGHT, 0), (NOON, 1)):
                main, lane = (rating.rate(area, area.edges[i], when, light, mode=mode)[0] for i in (0, 1))
                self.assertGreater(main, lane + 10, (mode, light))


    def test_car_may_go_60_percent_longer_for_main_roads(self):
        # Nitin, 23 Nov 2026: safety first; a car can take main roads up to 60% longer, walking stays at 30%
        far = (28.0, 77.02)
        north = [A, (28.0045, 77.0), (28.0045, 77.02), far]  # about 1.5x the direct lane
        els = [way(1, [1, 2], [A, far], highway="residential"),
               way(2, [1, 10, 11, 2], north, highway="secondary", name="Ring Road"),
               node(50, (28.002, 77.01), amenity="police", name="Thana")]
        els += [node(f"b{i}", (27.999 + 0.0007 * (i % 9), 77.0 + 0.001 * (i // 9)), building="yes") for i in range(9 * 21)]
        area = Area({"elements": els})
        car = next(r for r in area.routes(A, far, NIGHT, mode="car") if r["kind"] == "safest")
        self.assertEqual(car["stats"]["main_pct"], 100)
        self.assertTrue(all(r["length_m"] <= 1.3 * 1965 + 1 for r in area.routes(A, far, NIGHT)))


class LoopTest(unittest.TestCase):
    """22 Nov 2026, Lajpat Nagar to Defence Colony: the safest route drove 1.1 km down to Ring Road and back up the other
    carriageway, because extra main-road metres lifted its average. Such out-and-backs are now dropped."""

    def test_doubled_back_measures_an_out_and_back(self):
        end, C = (28.0, 77.02), (28.0, 77.0003)  # C is 30 m along the lane from A
        els = [way(1, [1, 2, 3], [A, C, end], highway="residential"),
               way(2, [1, 4, 5, 2], [A, (28.0022, 77.0), (28.0022, 77.0003), C], highway="primary", name="Ring Road")]
        area = Area({"elements": els})
        edge = lambda a, b: next(ei for n, ei in area.adj[a] if n == b)
        lane = [(1, edge(1, 2)), (2, edge(2, 3))]
        loop = [(1, edge(1, 4)), (4, edge(4, 5)), (5, edge(5, 2)), (2, edge(2, 3))]
        self.assertEqual(area._doubled_back(lane), 0)
        self.assertGreater(area._doubled_back(loop), 500)  # back within 40 m of A after ~520 m


class RuleAdditionsTest(unittest.TestCase):
    """Nitin's rule, 12 Nov 2026: at most 30% longer, shop-less main roads are not deserted, estimates are marked."""

    def test_no_route_is_more_than_30_percent_longer(self):
        far = (28.0, 77.02)  # about 2 km east; the lit detour north is 1.5x as long
        north = [A, (28.005, 77.0), (28.005, 77.02), far]
        els = [way(1, [1, 2], [A, far], highway="footway", lit="no"),
               way(2, [1, 10, 11, 2], north, highway="secondary", name="Ring Road", lit="yes", sidewalk="both")]
        routes = Area({"elements": els}).routes(A, far, NIGHT)
        self.assertTrue(all(r["length_m"] <= 1.3 * routes[1]["length_m"] for r in routes))  # routes[1] is the fastest
        self.assertTrue(all(r["same_as"] in (None, "safest") for r in routes))

    def test_main_road_without_shops_is_not_a_nothing_open_penalty(self):
        mid = (28.0, 77.012)
        shops = [node(50 + i, (28.0001, 77.0001 + i * 0.0001), shop="convenience", opening_hours="24/7", name=f"S{i}") for i in range(2)]
        score = lambda hw: Area({"elements": [way(1, [1, 2], [A, (28.0, 77.002)], highway="residential"),
                                              way(2, [2, 3], [(28.0, 77.002), mid], highway=hw)] + shops}).routes(A, mid, NIGHT)[0]
        main, lane = score("primary"), score("residential")
        self.assertGreater(main["stats"]["nothing_open_m"], 800)  # the fact is still reported
        self.assertGreater(main["score"], lane["score"])
        self.assertGreater(main["factors"]["People and open places"]["estimated"], 50)

    def test_measured_factors_are_not_marked_estimated(self):
        r = {x["kind"]: x for x in Area(fixture()).routes(A, B, NIGHT)}["safest"]
        self.assertEqual(r["factors"]["Main road"]["estimated"], 0)
        self.assertEqual(r["factors"]["Lighting"]["estimated"], 0)


class KnownPlacesTest(unittest.TestCase):
    def test_known_trips_gate(self):
        import known_places
        area = Area(fixture())
        row = lambda **kw: {"name": "home", "start_lat": A[0], "start_lon": A[1], "end_lat": B[0], "end_lon": B[1],
                            "when": NIGHT.isoformat(), "must_use": "", "must_avoid": "", **kw}
        self.assertEqual(known_places.check(lambda a, b: area, [row(must_use="market road")]), [])
        bad = known_places.check(lambda a, b: area, [row(must_use="Ring Road"), row(must_avoid="Market Road")])
        self.assertEqual([why for _, why in bad], ["does not follow Ring Road", "follows Market Road"])

        def nowhere(a, b):
            raise ValueError("no map")
        self.assertIn("no route", known_places.check(nowhere, [row()])[0][1])


class UnknownHoursTest(unittest.TestCase):
    """Shops with no published hours are unknown, not closed: they must not lengthen the 'nothing open' stretch."""

    def route(self, **hours):
        far = (28.0, 77.008)  # about 780 m of one street with three shops along it
        els = [way(1, [1, 2, 3, 4], [A, (28.0, 77.0027), (28.0, 77.0053), far], highway="residential")]
        for k, lon in enumerate((77.0013, 77.004, 77.0067)):
            els.append(node(50 + k, (28.0002, lon), shop="convenience", name=f"Shop {k}", **hours))
        return Area({"elements": els}).routes(A, far, LATE)[0]["stats"]

    def test_unknown_hours_are_not_counted_as_nothing_open(self):
        unknown = self.route()  # no opening_hours at all
        shut = self.route(opening_hours="Mo-Su 08:00-20:00")  # known to be shut at 02:00
        self.assertGreater(shut["nothing_open_m"], 700)
        self.assertLess(unknown["nothing_open_m"], 300)
        self.assertGreater(unknown["hours_unknown_m"], 700)  # reported as unknown instead
        self.assertEqual(shut["hours_unknown_m"], 0)
        self.assertEqual(unknown["open_now"], 0)  # and never counted as open


class ModeTest(unittest.TestCase):
    def test_shop_that_shuts_before_you_get_there_counts_as_closed(self):
        far = (28.0, 77.012)  # about 1.2 km, so a walk reaches the shop about 14 minutes after leaving
        els = [way(1, [1, 2], [A, far], highway="residential"),
               node(5, (28.0002, 77.011), shop="convenience", opening_hours="Mo-Su 08:00-22:05", name="Late Shop")]
        leave = NIGHT  # 22:00: open as you leave, shut by the time you pass it
        r = Area({"elements": els}).routes(A, far, leave)[0]
        shop = next(p for p in r["places"] if p["name"] == "Late Shop")
        self.assertIs(shop["open"], False)
        self.assertGreater(shop["minutes"], 5)
        self.assertEqual(r["look"]["groups"]["shop"], {"found": 1, "open": 0, "no_hours": 0})
        drive = Area({"elements": els}).routes(A, far, leave, mode="car")[0]
        self.assertIs(next(p for p in drive["places"] if p["name"] == "Late Shop")["open"], True)  # by car it's 3 min away

    def test_car_keeps_to_roads_and_one_way_streets(self):
        els = fixture()["elements"]
        area = Area({"elements": els})
        walk = {r["kind"]: r for r in area.routes(A, B, NIGHT)}
        car = {r["kind"]: r for r in area.routes(A, B, NIGHT, mode="car")}
        self.assertLess(walk["fastest"]["length_m"], 300)  # the footway
        self.assertGreater(car["fastest"]["length_m"], 350)  # cars can't use it
        self.assertEqual(car["fastest"]["mode"], "car")
        self.assertLess(car["fastest"]["minutes"], walk["safest"]["minutes"])
        one_way = [way(1, [1, 2], [A, B], highway="residential", oneway="yes"),
                   way(2, [1, 10, 11, 12, 13, 2], NORTH, highway="residential")]
        there = Area({"elements": one_way}).routes(A, B, NIGHT, mode="car")[1]
        back = Area({"elements": one_way}).routes(B, A, NIGHT, mode="car")[1]
        self.assertLess(there["length_m"], 300)  # with the one-way street
        self.assertGreater(back["length_m"], 350)  # against it: round the block
        self.assertLess(Area({"elements": one_way}).routes(B, A, NIGHT)[1]["length_m"], 300)  # walking ignores it

    def test_bike_avoids_steps_and_no_route_is_a_clear_error(self):
        els = [way(1, [1, 2], [A, B], highway="steps")]
        with self.assertRaises(ValueError):
            Area({"elements": els}).routes(A, B, NIGHT, mode="bike")
        self.assertEqual(Area({"elements": els}).routes(A, B, NIGHT)[0]["mode"], "walk")

    def test_extra_minutes_limit_and_headline(self):
        area = Area(fixture())
        r = {x["kind"]: x for x in area.routes(A, B, NIGHT)}
        self.assertIn("this way has", r["safest"]["headline"])
        self.assertIsNone(r["fastest"]["headline"])
        tight = area.routes(A, B, NIGHT, max_extra_min=1)
        self.assertEqual(tight[0]["checked"], 1)  # the lit detour is about 3 minutes longer, so it's left out
        self.assertEqual(r["safest"]["look"]["groups"]["pharmacy"]["found"], 1)
        self.assertTrue(all(0 <= p["frac"] <= 1 for p in r["safest"]["places"]))


class GeoapifyTest(unittest.TestCase):
    def test_places_merge_with_osm_and_keep_hours(self):
        import io, json
        from unittest import mock
        import tiles
        page = {"features": [
            {"properties": {"name": "Apollo Pharmacy", "lat": 28.0005, "lon": 77.002, "place_id": "a1", "opening_hours": "24/7",
                            "categories": ["healthcare.pharmacy"], "datasource": {"sourcename": "openstreetmap",
                            "raw": {"osm_type": "n", "osm_id": 300, "amenity": "pharmacy"}}}},
            {"properties": {"name": "Indian Oil", "lat": 28.0006, "lon": 77.001, "place_id": "b2",
                            "categories": ["service.vehicle.fuel", "service"], "datasource": {"sourcename": "other"}}},
        ]}
        with mock.patch.dict(os.environ, {"GEOAPIFY_KEY": "test"}), \
                mock.patch.object(tiles.urllib.request, "urlopen", return_value=io.BytesIO(json.dumps(page).encode())):
            got = tiles.geoapify(28.0, 77.0, 28.01, 77.01)["elements"]
        self.assertEqual((got[0]["type"], got[0]["id"], got[0]["tags"]["opening_hours"]), ("node", 300, "24/7"))
        self.assertEqual(got[1]["tags"]["amenity"], "fuel")
        area = Area({"elements": fixture()["elements"] + got[1:]})
        fuel = next(p for p in area.pois if p["name"] == "Indian Oil")
        self.assertEqual((fuel["group"], fuel["source"]), ("fuel", "Geoapify"))


if __name__ == "__main__":
    unittest.main()

from fastapi.testclient import TestClient

from app.backend.app import fastapi_app


def test_health_models_champions_and_predict():
    with TestClient(fastapi_app) as client:
        # Health
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        health_data = health_resp.json()
        assert health_data["status"] == "ok"
        assert len(health_data["models"]) == 5

        # Models
        models_resp = client.get("/models")
        assert models_resp.status_code == 200
        models = models_resp.json()
        assert {m["id"] for m in models} == {1, 2, 3, 4, 5}

        # Champions
        champs_resp = client.get("/champions")
        assert champs_resp.status_code == 200
        champs_data = champs_resp.json()
        assert champs_data["count"] >= 170
        assert len(champs_data["champions"]) == champs_data["count"]
        first_champ = champs_data["champions"][0]
        assert {
            "id",
            "key",
            "name",
            "tags",
            "info",
            "stats",
            "image_url",
            "loading_url",
            "splash_url",
        }.issubset(first_champ.keys())
        assert {"attack", "defense", "magic", "difficulty"}.issubset(first_champ["info"].keys())
        assert {
            "hp",
            "hpperlevel",
            "armor",
            "armorperlevel",
            "spellblock",
            "spellblockperlevel",
            "attackspeed",
            "attackspeedperlevel",
            "attackdamage",
            "attackrange",
            "movespeed",
        }.issubset(first_champ["stats"].keys())

        # Champions Meta Telemetry
        meta_resp = client.get("/champions/meta?region=ALL")
        assert meta_resp.status_code == 200
        meta_data = meta_resp.json()
        assert {"region", "available_regions", "total_matches", "champions"}.issubset(meta_data.keys())

        # Predict with partial draft (auto-padded to 5)
        payload = {
            "model_id": 2,
            "current_blue_picks": ["59"],
            "current_blue_bans": ["134", "141", "64"],
            "current_red_picks": [],
            "current_red_bans": ["78", "236", "526"],
            "blue_roles_available": [1, 0, 1, 1, 1],
            "red_roles_available": [1, 1, 1, 1, 1],
            "step": 7,
            "next_phase": 1,
            "next_side": 0,
        }
        pred_resp = client.post("/predict", json=payload)
        assert pred_resp.status_code == 200
        pred = pred_resp.json()
        assert len(pred["top_champions"]) == 10
        assert len(pred["recommendations"]) == 10
        # Ensure already used champions are excluded from recommendations
        used_ids = {59, 134, 141, 64, 78, 236, 526}
        assert used_ids.isdisjoint(set(pred["top_champions"]))
        assert len(pred["role_probabilities"]) == 5
        assert 0.0 <= pred["blue_winrate"] <= 1.0
        assert 0.0 <= pred["red_winrate"] <= 1.0

        # Non-existent model -> 404
        bad_resp = client.post("/predict", json={**payload, "model_id": 99})
        assert bad_resp.status_code == 404


def test_models_overview():
    with TestClient(fastapi_app) as client:
        resp = client.get("/models/overview")
        assert resp.status_code == 200
        data = resp.json()
        assert {"device", "generated_at", "models", "runs", "dataset"}.issubset(
            data.keys()
        )
        assert {m["id"] for m in data["models"]} == {1, 2, 3, 4, 5}
        assert isinstance(data["runs"], list)
        assert "available" in data["dataset"]

"""A two-character sequel whose Mara an earlier book already cast."""

from copy import deepcopy

from test_contracts import valid_document


def fixture():
    source = deepcopy(valid_document()["source"])
    source["blocks"][0]["text"] = "Captain Mara returned aboard the Dawn with her old navigator Ivo. Her crew still called her Red."
    source["blocks"][1]["text"] = "Bex was a newly hired baker from the distant colony, unrelated to Captain Mara."
    cast = {"characters": [], "roles": [{"id": "narrator_main", "kind": "narration", "character_id": None,
             "voice_id": "vn", "description": "Independent narrator."}],
            "voices": [{"id": "vn", "description": "Measured narrator.", "traits": []}]}
    for index, (name, description) in enumerate((("Mara", "Captain of the Dawn with navigator Ivo."),
                                                ("Bex", "A new baker from the distant colony.")), 1):
        cast["characters"].append({"id": f"c{index}", "name": name, "aliases": ["Red"] if index == 1 else [],
            "description": description, "voice_id": f"v{index}",
            "evidence": [{"block_id": f"b{index}", "quote": source["blocks"][index - 1]["text"]}]})
        cast["roles"].append({"id": f"r{index}", "kind": "dialogue", "character_id": f"c{index}",
                             "voice_id": f"v{index}", "description": "Character dialogue."})
        cast["voices"].append({"id": f"v{index}", "description": "Distinct clear voice.", "traits": []})
    prior_cast = {"characters": [{"id": "prior_mara", "name": "Mara", "aliases": ["Red"],
        "description": "Captain of the Dawn, whose old navigator is Ivo.", "voice_id": "prior_voice_mara", "evidence": []}],
        "roles": [{"id": "prior_role_mara", "kind": "dialogue", "character_id": "prior_mara", "voice_id": "prior_voice_mara", "description": "The captain speaking."}],
        "voices": [{"id": "prior_voice_mara", "description": "Established warm, measured captain voice.", "traits": []}]}
    registry = {"format": "epub-audiobook-series", "version": 1,
        "series_id": "00000000-0000-0000-0000-000000000001", "books": [{"source_fingerprint": "earlier-book",
        "book": {"id": "earlier", "title": "Earlier Journey"}, "cast": prior_cast}]}
    return source, cast, registry

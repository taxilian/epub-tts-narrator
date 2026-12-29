from copy import deepcopy
import unittest

from epub_tts_narrator.analysis_plan import plan_analysis
from epub_tts_narrator.narrator_read import MARKUP_CHARS, PREP_WINDOW_CHARS
from test_contracts import valid_document


class AnalysisPlanTests(unittest.TestCase):
    def chapters(self, count, characters):
        source = valid_document()["source"]
        block, chapter = source["blocks"][0], source["chapters"][0]
        source["blocks"] = [dict(deepcopy(block), id=f"b{index}", chapter_id=f"ch{index}", text="x" * characters)
                            for index in range(count)]
        source["chapters"] = [dict(chapter, id=f"ch{index}", title=f"Chapter {index}", block_ids=[f"b{index}"])
                              for index in range(count)]
        return source

    def test_requests_follow_the_windows_the_narrator_read_uses(self):
        size = MARKUP_CHARS - 1000    # one chapter a labeling group; a prep window holds one too
        self.assertGreater(2 * size, PREP_WINDOW_CHARS)
        result = plan_analysis(self.chapters(4, size))
        self.assertEqual((result["cast_reading_requests"], result["line_labeling_requests"]), (4, 4))
        self.assertEqual(result["baseline_model_requests"], 4 + 4 + 1)
        small = plan_analysis(self.chapters(4, 100))
        self.assertEqual((small["cast_reading_requests"], small["line_labeling_requests"]), (1, 1))
        self.assertTrue(small["request_count_is_estimate"])

    def test_plan_lists_chapters_and_quotations_and_leaves_the_source_alone(self):
        source = valid_document()["source"]
        original = deepcopy(source)
        result = plan_analysis(source)
        self.assertEqual(source, original)
        self.assertEqual(result["chapters"], [chapter["title"] for chapter in source["chapters"]])
        self.assertEqual(result["quotations"], 1)
        self.assertNotIn("series", result)


if __name__ == "__main__":
    unittest.main()

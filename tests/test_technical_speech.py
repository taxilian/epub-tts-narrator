import unittest

from epub_tts_narrator.renderer.quality import notation_equivalence
from epub_tts_narrator.technical_speech import keep_said, speak_text
from epub_tts_narrator.tex_speech import speak


class TechnicalSpeechTests(unittest.TestCase):
    def check(self, say, cases):
        for written, spoken in cases.items():
            with self.subTest(written):
                self.assertEqual(say(written), spoken)

    def test_formulas_are_worded_as_hambook_print_words_them(self):
        self.check(lambda tex: speak(tex)[0], {
            r"X_C = \frac{1}{2\pi fC}": "X sub C equals 1 over 2 pi f C",
            r"R_\text{total} = \frac{R_1 \times R_2}{R_1 + R_2}": "R sub total equals R sub 1 times R sub 2, over the quantity R sub 1 plus R sub 2",
            r"P = \frac{E^2}{R}": "P equals E squared over R",
            r"10 \times \log_{10}(2) \approx 3\text{ dB}": "10 times the log base 10 of 2 is about 3 decibels",
            r"I = \frac{12V}{4\Omega} = 3A": "I equals 12 volts over 4 ohms, equals 3 amps",
            r"10^{-6}": "10 to the power of negative 6", "x^3": "x to the power of 3", "468/14.25": "468 slash 14.25",
            "X/R": "X slash R", "2/10": "2 over 10", "-60": "negative 60", r"\frac{1}{4}": "one quarter",
            r"\begin{align*} P &= E \times I\\ &= 138 \text{ watts} \end{align*}":
                "Equation block: Equation 1: P equals E times I. Equation 2: equals 138 watts. End equation",
        })

    def test_a_fraction_in_a_power_is_said_as_one_quantity(self):
        self.assertEqual(speak(r"200\times10^{2/10}\approx317")[0],
                         "200 times 10 to the power of the quantity 2 over 10, is about 317")
        self.assertEqual(speak(r"\frac{10^{2}}{10}")[0], "10 squared over 10")

    def test_every_kind_of_subscript_is_said_the_same_way(self):
        self.check(lambda tex: speak(tex)[0], {
            "X_C": "X sub C", "R_1": "R sub 1", "f_0": "f sub zero", "S_{21}": "S sub 2 1", "E_{RMS}": "E sub RMS",
            r"R_\text{total}": "R sub total", "E_{peak}": "E sub peak", r"P_{\mathrm{avg}}": "P sub average",
            "E_{p-p}": "E peak to peak", r"f_{\text{MHz}}": "f in megahertz",
        })
        self.check(speak_text, {"C₀": "C sub zero", "CO₂": "CO2"})

    def test_a_slash_is_said_unless_it_means_something_else(self):
        self.check(speak_text, {
            "RTTY/data": "RTTY slash data", "80/75 m": "80 slash 75 meters", "anode / cathode": "anode slash cathode",
            "PL-259/SO-239": "PL-259 slash SO-239", "“/CEPT”": "“slash CEPT”", "90°F/32°C": "90 degrees Fahrenheit slash 32 degrees Celsius",
            "3/4": "three quarters", "5 bit/s": "5 bits per second", "4.5 dB/100 ft": "4.5 decibels per 100 feet",
            "3 V/m": "3 volts per meter", "Clarity: 9/10": "Clarity: 9 out of 10", "24/7": "twenty-four seven", "5/16": "5 over 16", "f/2": "f over 2",
        })

    def test_a_hyphen_left_for_the_next_word_is_not_a_minus(self):
        self.assertEqual(speak_text("FCC- or ITU-published"), "FCC- or ITU-published")
        self.assertEqual(speak_text("DC+ -> D2 -> DC-"), "DC plus to D2 to DC minus")

    def test_brackets_are_left_out_and_what_they_hold_is_said(self):
        # Drama 3 reads "[…]" and "<…>" as commands, so its engine refuses a line that still has them.
        self.check(speak_text, {
            'this is [your callsign]" (twice)': 'this is your callsign" (twice)',
            "structured as follows: [Prefix][Number][Suffix]": "structured as follows: Prefix, Number, Suffix",
            "press [Enter] [Tab]": "press Enter, Tab", "\\[optional\\]": "optional", "<callsign> de <callsign>":
            "callsign de callsign", "&lt;name&gt;": "name", "a stray ] or [ here": "a stray or here",
            "V < 5 and A > B": "V less than 5 and A more than B", "DC -> AC": "DC to AC"})

    def test_an_unknown_formula_command_is_named(self):
        self.assertEqual(speak(r"\frobnicate{x}")[1], [r"\frobnicate"])

    def test_units_ranges_signs_and_codes_are_said_in_words(self):
        self.check(speak_text, {
            "146.52 MHz": "146.52 megahertz", "144–148 MHz": "144 to 148 megahertz", "1 V": "1 volt", "a -6 dB loss": "a minus 6 decibel loss",
            "a 2:1 SWR": "a 2 to 1 SWR", "T5D03": "T 5 D 0 3", "KD7BBC": "K D 7 B B C", "1 mW/cm²": "1 milliwatt per square centimeter",
            "0.000001 volts": "0 point 0 zero 0 zero 0 one volts", "00, 01, 11": "0 0, 0 1, 1 1", "RG-8 / RG-213": "RG-8 slash RG-213",
            "20+ amps": "20 plus amps", "15 A": "15 amps", "300-3000 MHz": "300 to 3000 megahertz", "555-1234": "555-1234",
            "14.280 - 5.280 = 9.000 MHz": "14.280 minus 5.280 equals 9.000 megahertz",
            "See https://hamstudy.org/find-a-session.": "See https hamstudy dot org slash find a session.",
            "See hamstudy.org.": "See hamstudy.org.",
        })

    def test_an_abbreviation_being_explained_stays_an_abbreviation(self):
        self.check(speak_text, {
            'The abbreviation MHz stands for "megahertz".': 'The abbreviation M H z stands for "megahertz".',
            "measured in Hertz (Hz).": "measured in Hertz (H z).", "the dB scale": "the decibel scale",
        })

    def test_a_formulas_words_are_kept_and_its_last_number_takes_the_unit(self):
        kept = []
        line = f"so {keep_said('R equals 1', kept)} Ω here"
        self.assertEqual(speak_text(line, said=kept), "so R equals 1 ohm here")

    def test_symbols_a_recognizer_writes_match_the_words_said_and_nothing_else_does(self):
        for said, heard in (("146.52 megahertz", "146.52 MHz"), ("T 5 D 0 3", "T5D03"), ("2 to 1", "2:1"), ("A R R L", "ARRL"), ("0 point 0 zero 0 one volts", "0.0001 volts"),
                            ("minus 6 decibels", "-6 dB")):
            with self.subTest(said):
                self.assertIsNotNone(notation_equivalence(said, heard))
        for said, heard in (("5 watts", "5 volts"), ("5 milliwatts", "5 MW"), ("T 5 D 0 3", "T5D04"),
                            ("minus 6 decibels", "6 dB"), ("5 watts", "")):
            with self.subTest(said, heard=heard):
                self.assertIsNone(notation_equivalence(said, heard))

    def test_a_letter_in_a_question_number_is_never_a_unit(self):
        for said, right, wrong in (
                ("Question T 5 A 0 5: What is it?", "Question T5A05. What is it?", "Question T5A06. What is it?"),
                ("Question T 5 A 0 5: What is it?", "Question T 5 A 0 5. What is it?", "Question T5A5. What is it?"),
                ("T 1 F 0 1 and 15 amps", "T1F01 and 15A", "T1F01 and 50A"),
                ("Question E 9 V 1 0: Why?", "Question E9V10. Why?", "Question E9B10. Why?")):
            with self.subTest(right):
                self.assertIsNotNone(notation_equivalence(said, right))
                self.assertIsNone(notation_equivalence(said, wrong))
        self.assertIsNone(notation_equivalence("T 5 A 0 5", "T 5 amps 0 5 amps"))


if __name__ == "__main__":
    unittest.main()

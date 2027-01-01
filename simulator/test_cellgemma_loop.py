import hashlib
import inspect
import unittest
import warnings

import numpy as np

from simulator.cellgemma_loop import (
    CHANNEL_PRESETS,
    CHANNELS,
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_SENDER_PERMUTATION_SEED,
    EXPANDED_CHANNELS,
    EXPANDED_CONTACT_ONLY,
    MODES,
    Response,
    SMOKE_MAX_NEW_TOKENS,
    load_colab,
    make_prompt,
    messages,
    prepare,
    prepare_channels,
    prompt_rank_diff,
    residual,
    rollout,
    simulate,
    transwell_mask_warning,
    truncation_summary,
)


class FeedbackTests(unittest.TestCase):
    def setUp(self):
        self.start = np.array([[1., 1.], [3., 1.]])
        self.graph = [[0, 1], [1, 0]]
        self.pairs = [[0, 1]]

    def run_mode(self, mode):
        return rollout(self.start, self.graph, self.pairs, lambda x, k: [1., 0.], mode)[0]

    def test_synchronous_feedback(self):
        live, fixed = self.run_mode("exchange"), self.run_mode("fixed")
        np.testing.assert_array_equal(live[1], fixed[1])
        np.testing.assert_allclose(live[1,:,0], [1.375, 3.25])
        self.assertTrue((live[2,:,0] > fixed[2,:,0]).all())
        np.testing.assert_array_equal(self.start, live[0])

    def test_controls(self):
        np.testing.assert_array_equal(self.run_mode("off")[-1], self.start)
        for k, mode in enumerate(("first_receives", "second_receives")):
            final = self.run_mode(mode)[-1]
            np.testing.assert_array_equal(final[1-k], self.start[1-k])
            self.assertGreater(final[k,0], self.start[k,0])

    def test_permutation(self):
        x = np.array([[1., 1.], [2., 3.], [4., 1.]])
        graph = np.array([[0., 3., 1.], [1., 0., 2.], [0., 2., 0.]])
        order = [2, 0, 1]
        def run(a, g):
            return rollout(a, g, self.pairs, lambda y, k: y, steps=3)[0]
        np.testing.assert_allclose(run(x, graph)[:,order], run(x[order], graph[order][:,order]))

    def test_missing_receptor_or_ligand(self):
        pairs = np.array(self.pairs)
        self.assertEqual(messages(np.array([2., 0.]), self.start[0], pairs)[0], 0.)
        self.assertEqual(messages(self.start[0], np.array([0., 3.]), pairs)[0], 0.)

    def test_invalid_response(self):
        with self.assertRaises(ValueError):
            rollout(self.start, self.graph, self.pairs, lambda x, k: [np.nan, 0])

    def test_format_and_decoder(self):
        prompt = make_prompt(["A", "B"], np.array([3., 4.]), np.array([2., 0.]), "D")
        self.assertIn("Source: B A\n\nMean Global prediction: A\nTarget: ", prompt)
        w = {"bn0."+k: np.full(13, v) for k, v in
             [("weight", 1.), ("bias", 0.), ("running_mean", 0.), ("running_var", 1.)]}
        for layer in (1, 3, 5, 7):
            w[f"mlp.{layer}.weight"] = np.ones((1, 13 if layer == 1 else 1))
            w[f"mlp.{layer}.bias"] = np.zeros(1)
        w["mlp.7.weight"] *= -1
        v = residual("-A", {"A": 0}, np.ones(2), w)
        self.assertTrue(-1 <= v[0] < 0 and v[1] == 0)
        with self.assertRaises(ValueError):
            residual("+MISSING", {"A": 0}, np.ones(2), w)

    def test_truncation_defaults_and_summary(self):
        self.assertGreaterEqual(DEFAULT_MAX_NEW_TOKENS, 2048)
        self.assertGreater(DEFAULT_MAX_NEW_TOKENS, SMOKE_MAX_NEW_TOKENS)
        sig = inspect.signature(load_colab)
        self.assertEqual(sig.parameters["limit"].default, DEFAULT_MAX_NEW_TOKENS)

        clean = truncation_summary({"a": {"tokens": 100, "truncated": False}})
        self.assertEqual(clean["unique_calls"], 1)
        self.assertEqual(clean["truncated"], 0)
        self.assertEqual(clean["truncated_keys"], [])
        self.assertEqual(clean["warning"], "")

        dirty = truncation_summary({
            "b": {"tokens": 512, "truncated": True},
            "a": {"tokens": 100, "truncated": False},
        })
        self.assertEqual(dirty["unique_calls"], 2)
        self.assertEqual(dirty["truncated"], 1)
        self.assertEqual(dirty["truncated_keys"], ["b"])
        self.assertIn("WARNING:", dirty["warning"])
        self.assertIn("decoder ranks", dirty["warning"])

    def test_make_prompt_deterministic_ties(self):
        names = ["ZETA", "ALPHA", "MID", "BETA"]
        state = np.array([2.0, 2.0, 0.0, 2.0])
        baseline = np.array([1.0, 1.0, 1.0, 1.0])
        p1 = make_prompt(names, state, baseline, "D")
        self.assertIn("Source: ALPHA BETA ZETA\n\nMean Global prediction: ALPHA BETA MID ZETA\n", p1)
        perm = [2, 3, 0, 1]
        p2 = make_prompt([names[i] for i in perm], state[perm], baseline[perm], "D")
        self.assertEqual(hashlib.sha256(p1.encode()).hexdigest(),
                         hashlib.sha256(p2.encode()).hexdigest())

    def test_rollout_top_k_channels(self):
        start = np.array([[1., 2., 3., 1.], [1., 2., 3., 1.]])
        pairs = [[0, 3], [1, 3], [2, 3]]
        def respond(x, k):
            out = np.zeros_like(x)
            out[k] = 1.0
            return out
        hist, events = rollout(start, self.graph, pairs, respond, steps=1, top_k_channels=2)
        self.assertEqual(events[0]["channels"], [2, 1])
        self.assertEqual(len(events[0]["strengths"]), 2)
        # Channel 0 was excluded by top_k=2; channels 1 and 2 both updated.
        self.assertEqual(hist[1, 0, 0], start[0, 0])
        self.assertGreater(hist[1, 0, 1], start[0, 1])
        self.assertGreater(hist[1, 0, 2], start[0, 2])
        # top_k_channels=None includes all active positive channels.
        hist_all, events_all = rollout(start, self.graph, pairs, respond, steps=1, top_k_channels=None)
        self.assertEqual(events_all[0]["channels"], [2, 1, 0])
        self.assertGreater(hist_all[1, 0, 0], start[0, 0])

    def test_rollout_transwell_contact_masking(self):
        start = np.array([[5., 1., 1.], [5., 1., 1.]])
        pairs = [[0, 2], [1, 2]]  # channel 0 stronger, marked contact_only
        contact_only = [True, False]
        def respond(x, k):
            out = np.zeros_like(x)
            out[k] = 1.0
            return out
        _, ev_direct = rollout(start, self.graph, pairs, respond, steps=1,
                               assay="direct", contact_only=contact_only)
        self.assertEqual(ev_direct[0]["channel"], 0)
        hist_tw, ev_tw = rollout(start, self.graph, pairs, respond, steps=1,
                                 assay="transwell", contact_only=contact_only)
        self.assertEqual(ev_tw[0]["channel"], 1)
        self.assertEqual(hist_tw[1, 0, 0], start[0, 0])
        self.assertGreater(hist_tw[1, 0, 1], start[0, 1])
        with self.assertRaises(ValueError):
            rollout(start, self.graph, pairs, respond, steps=1, assay="invalid")
        with self.assertRaises(ValueError):
            rollout(start, self.graph, pairs, respond, steps=1, contact_only=[True])

    def test_transwell_mask_warning_and_rollout_validation(self):
        self.assertEqual(transwell_mask_warning("direct", None), "")
        self.assertEqual(transwell_mask_warning("direct", [False, False]), "")
        self.assertEqual(transwell_mask_warning("transwell", [True, False]), "")
        warn_none = transwell_mask_warning("transwell", None)
        warn_false = transwell_mask_warning("transwell", [False, False])
        self.assertIn("WARNING:", warn_none)
        self.assertIn("WARNING:", warn_false)
        with self.assertRaises(ValueError):
            transwell_mask_warning("invalid", None)

        start = np.array([[5., 1., 1.], [5., 1., 1.]])
        pairs = [[0, 2], [1, 2]]
        respond = lambda x, k: np.zeros_like(x)

        with self.assertWarns(UserWarning):
            rollout(start, self.graph, pairs, respond, steps=1,
                    assay="transwell", contact_only=None)
        with self.assertWarns(UserWarning):
            rollout(start, self.graph, pairs, respond, steps=1,
                    assay="transwell", contact_only=[False, False])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            rollout(start, self.graph, pairs, respond, steps=1,
                    assay="transwell", contact_only=[True, False])
        self.assertEqual(len(caught), 0)

    def test_messages_and_rollout_subtract_autocrine(self):
        pairs = np.array([[0, 2], [1, 2]])
        rec = np.array([2.0, 4.0, 3.0])
        snd_same = rec.copy()
        snd_diff = np.array([6.0, 1.0, 3.0])

        # Identical partner yields zero heterotypic-minus-autocrine signal.
        np.testing.assert_array_equal(
            messages(rec, snd_same, pairs, subtract_autocrine=True),
            np.zeros(2),
        )
        # Asymmetric partner: channel 0 > 0, channel 1 clipped at 0.
        raw = messages(rec, snd_diff, pairs, subtract_autocrine=False)
        auto = messages(rec, rec, pairs, subtract_autocrine=False)
        diff = messages(rec, snd_diff, pairs, subtract_autocrine=True)
        np.testing.assert_allclose(diff, np.maximum(0.0, raw - auto))
        self.assertGreater(diff[0], 0.0)
        self.assertEqual(diff[1], 0.0)

        # Rollout with identical cells and subtract_autocrine=True produces no updates.
        same_start = np.stack([rec, rec])
        hist_same, ev_same = rollout(same_start, self.graph, pairs,
                                     lambda x, k: np.ones_like(x), steps=2,
                                     subtract_autocrine=True)
        self.assertEqual(ev_same, [])
        np.testing.assert_array_equal(hist_same[-1], same_start)

        # Asymmetric cells: receiver 0 sees positive channel 0, receiver 1 sees positive channel 1.
        asym_start = np.stack([rec, snd_diff])
        hist_asym, ev_asym = rollout(asym_start, self.graph, pairs,
                                     lambda x, k: np.array([0.0, 0.0, 1.0]), steps=1,
                                     subtract_autocrine=True)
        self.assertEqual([e["channel"] for e in ev_asym], [0, 1])
        self.assertAlmostEqual(ev_asym[0]["strength"], float(diff[0]), places=12)
        self.assertGreater(hist_asym[1, 0, 2], asym_start[0, 2])
        with self.assertRaises(ValueError):
            rollout(asym_start, self.graph, pairs, lambda x, k: np.zeros_like(x),
                    subtract_autocrine="yes")

    def test_sender_permutation_mode_determinism_and_receiver_preserved(self):
        self.assertIn("sender_permutation", MODES)
        self.assertEqual(MODES[:3], ("off", "fixed", "exchange"))
        self.assertEqual(DEFAULT_SENDER_PERMUTATION_SEED, 1729)

        start = np.array([
            [0.5, 1.0, 2.0, 4.0, 8.0, 1.5, 3.0, 0.2],
            [7.0, 0.1, 5.0, 0.3, 0.4, 6.0, 2.5, 4.5],
        ])
        pairs = [[0, 6], [1, 7], [2, 6], [3, 7]]
        def respond(x, k):
            out = np.zeros_like(x)
            out[k] = 0.5
            return out

        h1, e1 = rollout(start, self.graph, pairs, respond,
                         mode="sender_permutation", steps=2)
        h2, e2 = rollout(start, self.graph, pairs, respond,
                         mode="sender_permutation", steps=2)
        np.testing.assert_array_equal(h1, h2)
        self.assertEqual(e1, e2)

        # Verify exact match with manual permutation of sender only (receiver unpermuted).
        perm = np.random.default_rng(1729).permutation(start.shape[1])
        expected_sig0 = messages(start[0], start[1][perm], pairs)
        expected_ch0 = int(np.argmax(expected_sig0))
        self.assertEqual(e1[0]["channel"], expected_ch0)
        self.assertAlmostEqual(e1[0]["strength"], float(expected_sig0[expected_ch0]), places=12)

        # Different seed produces a different permutation / strength.
        h_alt, _ = rollout(start, self.graph, pairs, respond,
                           mode="sender_permutation", steps=2,
                           sender_permutation_seed=99)
        self.assertFalse(np.allclose(h1, h_alt))

        # Node-order permutation invariance holds in sender_permutation mode.
        x3 = np.vstack([start, np.array([1.2, 3.4, 0.5, 6.7, 2.1, 0.9, 4.0, 1.1])])
        g3 = np.array([[0., 2., 1.], [1., 0., 3.], [2., 1., 0.]])
        order = [2, 0, 1]
        a = rollout(x3, g3, pairs, respond, mode="sender_permutation", steps=2)[0]
        b = rollout(x3[order], g3[order][:, order], pairs, respond,
                    mode="sender_permutation", steps=2)[0]
        np.testing.assert_allclose(a[:, order], b)

        with self.assertRaises(ValueError):
            rollout(start, self.graph, pairs, respond, mode="sender_permutation",
                    sender_permutation_seed=True)

    def test_simulate_forwards_optional_kwargs(self):
        symbols = [g for pair in CHANNELS for g in pair] + ["EXTRA"]
        n = len(symbols)
        raw0 = np.linspace(100.0, 500.0, n)
        raw1 = np.linspace(500.0, 100.0, n)
        # Ensure cell 0 and cell 1 have distinct ligand levels across channels.
        cpm0 = np.log1p(raw0 * (1e6 / raw0.sum()))
        cpm1 = np.log1p(raw1 * (1e6 / raw1.sum()))
        payload = {
            "ids": [f"ENSG{i:04d}" for i in range(n)],
            "symbols": symbols,
            "cpm_log": [cpm0.tolist(), cpm1.tolist()],
        }
        def backend(state, ch):
            out = np.zeros_like(state)
            out[ch] = 0.25
            return out

        contact_only = [True] + [False] * (len(CHANNELS) - 1)
        trajs, log = simulate(
            payload,
            backend,
            steps=1,
            modes=("off", "exchange", "sender_permutation"),
            top_k_channels=2,
            assay="transwell",
            contact_only=contact_only,
            subtract_autocrine=True,
            sender_permutation_seed=42,
        )
        self.assertEqual(set(trajs.keys()), {"off", "exchange", "sender_permutation"})
        np.testing.assert_array_equal(trajs["off"][-1], trajs["off"][0])
        # Channel 0 was masked by contact_only in transwell mode.
        for entry in log:
            if "channels" in entry:
                self.assertNotIn(0, entry["channels"])
                self.assertLessEqual(len(entry["channels"]), 2)
        # Verify sender_permutation trajectory matches direct rollout with identical kwargs.
        x = np.asarray(payload["cpm_log"], dtype=float)
        pairs = np.array([[symbols.index(a), symbols.index(b)] for a, b in CHANNELS])
        expected_sp, _ = rollout(
            x, [[0, 1], [1, 0]], pairs, backend,
            mode="sender_permutation", steps=1, top_k_channels=2,
            assay="transwell", contact_only=contact_only,
            subtract_autocrine=True, sender_permutation_seed=42,
        )
        np.testing.assert_allclose(trajs["sender_permutation"], expected_sp)

    def _make_payload(self, symbols, raw0=None, raw1=None):
        n = len(symbols)
        if raw0 is None:
            raw0 = np.linspace(100.0, 500.0, n)
        else:
            raw0 = np.asarray(raw0, dtype=float)
        if raw1 is None:
            raw1 = np.linspace(500.0, 100.0, n)
        else:
            raw1 = np.asarray(raw1, dtype=float)
        cpm0 = np.log1p(raw0 * (1e6 / raw0.sum()))
        cpm1 = np.log1p(raw1 * (1e6 / raw1.sum()))
        return {
            "ids": [f"ENSG{i:04d}" for i in range(n)],
            "symbols": list(symbols),
            "cpm_log": [cpm0.tolist(), cpm1.tolist()],
        }

    def test_token_limit_and_tme31_preset_definitions(self):
        self.assertEqual(DEFAULT_MAX_NEW_TOKENS, 8192)
        self.assertEqual(SMOKE_MAX_NEW_TOKENS, 512)
        self.assertEqual(len(CHANNELS), 6)
        self.assertEqual(len(EXPANDED_CHANNELS), 31)
        self.assertEqual(len(set(EXPANDED_CHANNELS)), 31)
        self.assertEqual(len(EXPANDED_CONTACT_ONLY), 31)
        self.assertEqual(EXPANDED_CONTACT_ONLY[:20], (False,) * 20)
        self.assertEqual(EXPANDED_CONTACT_ONLY[20:], (True,) * 11)
        self.assertEqual(CHANNEL_PRESETS["legacy6"], (CHANNELS, (False,) * 6))
        self.assertEqual(CHANNEL_PRESETS["tme31"], (EXPANDED_CHANNELS, EXPANDED_CONTACT_ONLY))

    def test_prepare_channels_full_partial_and_errors(self):
        all_genes = list(dict.fromkeys(g for pair in EXPANDED_CHANNELS for g in pair))
        symbols = [""] + all_genes + ["EXTRA_GENE", ""]
        payload = self._make_payload(symbols)

        x, panel, pairs, active_ch, active_contact = prepare_channels(payload, preset="tme31")
        self.assertEqual(x.shape, (2, len(symbols)))
        self.assertEqual(len(panel), len(all_genes) + 1)
        self.assertEqual(pairs.shape, (31, 2))
        self.assertEqual(active_ch, EXPANDED_CHANNELS)
        self.assertEqual(active_contact, EXPANDED_CONTACT_ONLY)
        for row, (lig, rec) in zip(pairs, active_ch):
            self.assertEqual(symbols[row[0]], lig)
            self.assertEqual(symbols[row[1]], rec)

        # legacy6 matches prepare()
        x_leg, panel_leg, pairs_leg = prepare(payload)
        x_p, panel_p, pairs_p, ch_p, contact_p = prepare_channels(payload, preset="legacy6")
        np.testing.assert_array_equal(x_p, x_leg)
        np.testing.assert_array_equal(panel_p, panel_leg)
        np.testing.assert_array_equal(pairs_p, pairs_leg)
        self.assertEqual(ch_p, CHANNELS)
        self.assertEqual(contact_p, (False,) * 6)

        # Missing genes are skipped gracefully while preserving order & contact flags.
        partial_symbols = ["", "IFNG", "IFNGR1", "TGFB1", "CD274", "PDCD1", "JAG1", "NOTCH1"]
        # TGFB1 lacks TGFBR1 -> skipped; IFNG/IFNGR1 (soluble), CD274/PDCD1 & JAG1/NOTCH1 (contact) kept.
        partial_payload = self._make_payload(partial_symbols)
        _, _, p_pairs, p_ch, p_contact = prepare_channels(partial_payload, preset="tme31")
        self.assertEqual(p_ch, (("IFNG", "IFNGR1"), ("CD274", "PDCD1"), ("JAG1", "NOTCH1")))
        self.assertEqual(p_contact, (False, True, True))
        self.assertEqual(p_pairs.tolist(), [[1, 2], [4, 5], [6, 7]])

        # Unknown preset raises ValueError.
        with self.assertRaises(ValueError):
            prepare_channels(payload, preset="unknown_preset")

        # Zero matched pairs raises ValueError.
        no_match_payload = self._make_payload(["GENE_X", "GENE_Y", "IFNG"])
        with self.assertRaises(ValueError):
            prepare_channels(no_match_payload, preset="tme31")

    def test_response_accepts_custom_channels(self):
        w = {"bn0." + k: np.full(13, v) for k, v in
             [("weight", 1.), ("bias", 0.), ("running_mean", 0.), ("running_var", 1.)]}
        for layer in (1, 3, 5, 7):
            w[f"mlp.{layer}.weight"] = np.ones((1, 13 if layer == 1 else 1))
            w[f"mlp.{layer}.bias"] = np.zeros(1)
        names = ["IFNG", "IFNGR1", "CD274", "PDCD1"]
        means = {g: 0.1 for g in names}
        descriptions = {
            "IFNG": "IFNG soluble interferon gamma",
            "CD274": "PD-L1 checkpoint ligand",
        }
        seen_prompts = []

        def fake_generate(prompt):
            seen_prompts.append(prompt)
            return {"text": "+PDCD1", "tokens": 2, "truncated": False}

        active_channels = (("IFNG", "IFNGR1"), ("CD274", "PDCD1"))
        resp = Response(names, means, descriptions, w, fake_generate, channels=active_channels)
        self.assertEqual(resp.channels, active_channels)
        out = resp(np.array([1.0, 1.0, 2.0, 1.0]), channel=1)
        self.assertEqual(len(seen_prompts), 1)
        self.assertIn("CD274\nPD-L1 checkpoint ligand", seen_prompts[0])
        self.assertGreater(out[3], 0.0)

        # Default channels remains CHANNELS for backward compatibility.
        resp_default = Response(names, means, descriptions, w, fake_generate)
        self.assertEqual(resp_default.channels, CHANNELS)

    def test_tme31_direct_vs_transwell_divergence(self):
        all_genes = list(dict.fromkeys(g for pair in EXPANDED_CHANNELS for g in pair))
        raw0 = np.full(len(all_genes), 10.0)
        raw1 = np.full(len(all_genes), 10.0)
        # Boost contact-dependent CD274/PDCD1 well above soluble channels.
        raw0[all_genes.index("CD274")] = 5000.0
        raw1[all_genes.index("CD274")] = 5000.0
        raw0[all_genes.index("PDCD1")] = 5000.0
        raw1[all_genes.index("PDCD1")] = 5000.0
        raw0[all_genes.index("IFNG")] = 500.0
        raw1[all_genes.index("IFNG")] = 500.0
        raw0[all_genes.index("IFNGR1")] = 500.0
        raw1[all_genes.index("IFNGR1")] = 500.0

        payload = self._make_payload(all_genes, raw0=raw0, raw1=raw1)
        x, _, pairs, active_ch, active_contact = prepare_channels(payload, preset="tme31")
        cd274_idx = active_ch.index(("CD274", "PDCD1"))
        ifng_idx = active_ch.index(("IFNG", "IFNGR1"))

        def respond(state, ch):
            out = np.zeros_like(state)
            out[ch] = 1.0
            return out

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            h_direct, ev_direct = rollout(
                x, self.graph, pairs, respond, steps=1,
                assay="direct", contact_only=active_contact,
            )
            h_tw, ev_tw = rollout(
                x, self.graph, pairs, respond, steps=1,
                assay="transwell", contact_only=active_contact,
            )
        self.assertEqual(len(caught), 0)
        self.assertEqual(ev_direct[0]["channel"], cd274_idx)
        self.assertEqual(ev_tw[0]["channel"], ifng_idx)
        self.assertFalse(np.allclose(h_direct[-1], h_tw[-1]))

    def test_min_expr_gate_blocks_silent_genes_and_preserves_expressed(self):
        # Gene 0: 0.0 (silent), Gene 1: 0.1 (at boundary), Gene 2: 2.0 (expressed), Gene 3: 3.0 (receptor)
        start = np.array([
            [0.0, 0.1, 2.0, 3.0],
            [0.0, 0.1, 2.0, 3.0],
        ])
        pairs = [[2, 3], [1, 3]]

        def hallucinating_respond(state, ch):
            # Attempts to activate all genes, including silent gene 0 and boundary gene 1.
            return np.array([5.0, 5.0, 1.0, 0.5])

        # Default min_expr_gate=0.0 allows silent genes to be updated (backward compatible).
        h_ungated, _ = rollout(start, self.graph, pairs, hallucinating_respond,
                               steps=1, top_k_channels=1, min_expr_gate=0.0)
        self.assertGreater(h_ungated[1, 0, 0], 0.0)
        self.assertGreater(h_ungated[1, 0, 1], 0.1)

        # With min_expr_gate=0.1, genes <= 0.1 (idx 0 and 1) are blocked; idx 2 and 3 update.
        for top_k in (1, 2, None):
            h_gated, _ = rollout(start, self.graph, pairs, hallucinating_respond,
                                 steps=2, top_k_channels=top_k, min_expr_gate=0.1)
            np.testing.assert_array_equal(
                h_gated[:, :, 0], np.broadcast_to(start[:, 0], h_gated[:, :, 0].shape)
            )
            np.testing.assert_array_equal(
                h_gated[:, :, 1], np.broadcast_to(start[:, 1], h_gated[:, :, 1].shape)
            )
            self.assertTrue((h_gated[-1, :, 2] > start[:, 2]).all())
            self.assertTrue((h_gated[-1, :, 3] > start[:, 3]).all())

        # Validation rejects negative, non-finite, bool, and non-numeric gates.
        for bad_gate in (-0.01, np.nan, np.inf, True, "0.1"):
            with self.assertRaises(ValueError):
                rollout(start, self.graph, pairs, hallucinating_respond,
                        steps=1, min_expr_gate=bad_gate)

        # simulate() forwards min_expr_gate cleanly.
        symbols = [g for pair in CHANNELS for g in pair] + ["SILENT_GENE"]
        raw0 = np.full(len(symbols), 100.0)
        raw1 = np.full(len(symbols), 100.0)
        raw0[-1] = 0.0
        raw1[-1] = 0.0
        payload = self._make_payload(symbols, raw0=raw0, raw1=raw1)

        def backend(state, ch):
            out = np.zeros_like(state)
            out[0] = 1.0
            out[-1] = 5.0  # hallucination on SILENT_GENE
            return out

        trajs_gated, _ = simulate(payload, backend, steps=1, modes=("exchange",),
                                  min_expr_gate=0.05)
        self.assertEqual(trajs_gated["exchange"][1, 0, -1], 0.0)
        self.assertGreater(trajs_gated["exchange"][1, 0, 0], trajs_gated["exchange"][0, 0, 0])

        trajs_ungated, _ = simulate(payload, backend, steps=1, modes=("exchange",),
                                    min_expr_gate=0.0)
        self.assertGreater(trajs_ungated["exchange"][1, 0, -1], 0.0)

    def test_truncation_summary_length_and_repetition_diagnostics(self):
        empty = truncation_summary({})
        self.assertEqual(empty["unique_calls"], 0)
        self.assertEqual(empty["truncated"], 0)
        self.assertEqual(empty["truncated_keys"], [])
        self.assertEqual(empty["warning"], "")
        self.assertEqual(empty["max_tokens"], 0)
        self.assertIsNone(empty["min_unique_word_ratio"])

        no_text = truncation_summary({"k1": {"tokens": 42, "truncated": False}})
        self.assertEqual(no_text["max_tokens"], 42)
        self.assertIsNone(no_text["min_unique_word_ratio"])

        unique_only = truncation_summary({
            "k1": {"tokens": 300, "truncated": False, "text": "+IFNG +STAT1 -IL10 -MYC"},
            "k2": {"tokens": 120, "truncated": False, "text": "   "},
        })
        self.assertEqual(unique_only["max_tokens"], 300)
        self.assertAlmostEqual(unique_only["min_unique_word_ratio"], 1.0)

        looped = truncation_summary({
            "good": {"tokens": 400, "truncated": False, "text": "+A +B +C +D"},
            "loop": {"tokens": 8192, "truncated": True, "text": "+A +A +A +A"},
        })
        self.assertEqual(looped["max_tokens"], 8192)
        self.assertAlmostEqual(looped["min_unique_word_ratio"], 0.25)
        self.assertEqual(looped["truncated"], 1)
        self.assertEqual(looped["truncated_keys"], ["loop"])
        self.assertEqual(looped["repetition_stopped"], 0)

    def test_residual_deduplicate_same_sign_and_conflicting_sign(self):
        # Construct non-trivial weights where rank, group counts, and sign all affect output.
        w = {"bn0." + k: np.full(13, v) for k, v in
             [("weight", 1.), ("bias", 0.), ("running_mean", 0.), ("running_var", 1.)]}
        # Feature layout: [1-k, rank, len(+), len(-), 0..0, 1, baseline[i]]
        w["mlp.1.weight"] = np.array([[2.0, 0.5, 0.3, 0.2, 0, 0, 0, 0, 0, 0, 0, 0.1, 0.4]])
        w["mlp.1.bias"] = np.zeros(1)
        for layer in (3, 5, 7):
            w[f"mlp.{layer}.weight"] = np.ones((1, 1))
            w[f"mlp.{layer}.bias"] = np.zeros(1)

        lookup = {"A": 0, "B": 1, "C": 2}
        baseline = np.array([1.0, 2.0, 3.0])

        clean_prefix = "+A +B -C"
        repeated_tail = "+A +B -C +A +B +A -C +B"
        v_clean = residual(clean_prefix, lookup, baseline, w, deduplicate=True)
        v_dedup = residual(repeated_tail, lookup, baseline, w, deduplicate=True)
        v_default = residual(repeated_tail, lookup, baseline, w)
        v_raw = residual(repeated_tail, lookup, baseline, w, deduplicate=False)

        np.testing.assert_array_equal(v_dedup, v_clean)
        np.testing.assert_array_equal(v_default, v_clean)
        # Without deduplication, repeated tail inflates group lengths and alters values.
        self.assertFalse(np.allclose(v_raw, v_clean))

        # Conflicting +/- duplicate: first occurrence wins (+A kept, later -A ignored).
        conflict_text = "+A +B -A -C"
        v_conflict_dedup = residual(conflict_text, lookup, baseline, w, deduplicate=True)
        np.testing.assert_array_equal(v_conflict_dedup, v_clean)
        v_conflict_raw = residual(conflict_text, lookup, baseline, w, deduplicate=False)
        self.assertFalse(np.allclose(v_conflict_raw, v_clean))

        # Reverse conflict: -A first, +A later -> matches "-A +B -C".
        v_rev_clean = residual("-A +B -C", lookup, baseline, w, deduplicate=True)
        v_rev_conflict = residual("-A +B +A -C", lookup, baseline, w, deduplicate=True)
        np.testing.assert_array_equal(v_rev_conflict, v_rev_clean)

    def test_prompt_rank_diff(self):
        names = ["ZETA", "ALPHA", "BETA", "GAMMA", "ZERO"]
        a = np.array([2.0, 2.0, 1.0, 0.5, 0.0])  # ranked: ALPHA, ZETA, BETA, GAMMA
        # Identical vectors
        same = prompt_rank_diff(names, a, a.copy(), top_n=1000)
        self.assertEqual(same, dict(rank_changes=0, set_overlap=4, jaccard=1.0))

        # Swapped top-2 ranks, identical top-3 set
        b = np.array([2.5, 2.0, 1.0, 0.5, 0.0])  # ranked: ZETA, ALPHA, BETA, GAMMA
        swapped = prompt_rank_diff(names, a, b, top_n=3)
        self.assertEqual(swapped["rank_changes"], 2)
        self.assertEqual(swapped["set_overlap"], 3)
        self.assertAlmostEqual(swapped["jaccard"], 1.0)

        # Different top-2 membership
        c = np.array([0.1, 2.0, 3.0, 0.5, 0.0])  # top-2: BETA, ALPHA vs ALPHA, ZETA
        shifted = prompt_rank_diff(names, a, c, top_n=2)
        self.assertEqual(shifted["rank_changes"], 2)
        self.assertEqual(shifted["set_overlap"], 1)
        self.assertAlmostEqual(shifted["jaccard"], 1.0 / 3.0)

        # All-zero vectors
        zeros = np.zeros(len(names))
        self.assertEqual(prompt_rank_diff(names, zeros, zeros, top_n=10),
                         dict(rank_changes=0, set_overlap=0, jaccard=1.0))

        # Validation
        with self.assertRaises(ValueError):
            prompt_rank_diff(names, a, b, top_n=0)
        with self.assertRaises(ValueError):
            prompt_rank_diff(names, a, b, top_n=True)
        with self.assertRaises(ValueError):
            prompt_rank_diff(names, a[:3], b, top_n=2)

    def test_coupling_gain_in_rollout_and_simulate(self):
        start = np.array([[1., 2., 3., 1.], [1., 2., 3., 1.]])
        pairs = [[0, 3], [1, 3], [2, 3]]

        def respond(x, k):
            out = np.zeros_like(x)
            out[k] = 0.5
            return out

        for top_k in (1, 2, None):
            h1, _ = rollout(start, self.graph, pairs, respond, steps=1,
                            top_k_channels=top_k, coupling_gain=1.0)
            h3, _ = rollout(start, self.graph, pairs, respond, steps=1,
                            top_k_channels=top_k, coupling_gain=3.0)
            np.testing.assert_allclose(h3[1] - start, 3.0 * (h1[1] - start))

        for bad_gain in (0.0, -1.0, np.nan, np.inf, True, "2.0"):
            with self.assertRaises(ValueError):
                rollout(start, self.graph, pairs, respond, steps=1,
                        coupling_gain=bad_gain)

        # simulate() forwards coupling_gain
        symbols = [g for pair in CHANNELS for g in pair] + ["EXTRA"]
        payload = self._make_payload(symbols)

        def backend(state, ch):
            out = np.zeros_like(state)
            out[ch] = 0.2
            return out

        t1, _ = simulate(payload, backend, steps=1, modes=("exchange",), coupling_gain=1.0)
        t2, _ = simulate(payload, backend, steps=1, modes=("exchange",), coupling_gain=2.5)
        x0 = t1["exchange"][0]
        np.testing.assert_allclose(t2["exchange"][1] - x0, 2.5 * (t1["exchange"][1] - x0))

    def test_truncation_summary_reports_repetition_stopped(self):
        summary = truncation_summary({
            "clean": {"tokens": 500, "truncated": False, "stopped_by_repetition": False,
                      "text": "+A +B +C"},
            "rep1": {"tokens": 1024, "truncated": True, "stopped_by_repetition": True,
                     "text": "+A +B +A +B"},
            "rep2": {"tokens": 768, "truncated": True, "stopped_by_repetition": True,
                     "text": "+X +Y +X +Y"},
            "limit_only": {"tokens": 8192, "truncated": True,
                           "text": "+G1 +G2 +G3 +G4"},
        })
        self.assertEqual(summary["unique_calls"], 4)
        self.assertEqual(summary["truncated"], 3)
        self.assertEqual(summary["repetition_stopped"], 2)
        self.assertEqual(summary["max_tokens"], 8192)
        self.assertAlmostEqual(summary["min_unique_word_ratio"], 0.5)

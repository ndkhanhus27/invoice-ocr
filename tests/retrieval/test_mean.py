"""Check mean aggregation and top-two gates with exact synthetic similarities."""
import unittest
from invoice_ocr.retrieval.search import rank_templates,decide
from invoice_ocr.retrieval.evaluate import retrieve


def row(key,label,split='train'):
    return dict(document_id=key,template_id=label,split=split,first_page=key+'.jpg')


class MeanRetrievalTests(unittest.TestCase):
    def test_mean_changes_winner_from_best_single_sample_and_handles_unequal_counts(self):
        rows=[row('a1','A'),row('a2','A'),row('b1','B'),row('b2','B'),row('b3','B')]
        vectors=[[1,0],[-1,0],[.8,.6],[.8,.6],[.8,.6]]
        ranked=rank_templates(rows,vectors,[[1,0]])
        self.assertEqual([r['template_id'] for r in ranked],['B','A'])
        self.assertAlmostEqual(ranked[0]['score'],.8,places=6)
        self.assertAlmostEqual(ranked[1]['score'],0,places=6)
        self.assertEqual([r['support_count'] for r in ranked],[3,2])
        self.assertEqual(ranked[1]['best_support_score'],1)
        self.assertEqual(ranked[0]['aggregation'],'mean_cosine')
        self.assertEqual(ranked,rank_templates(rows[::-1],vectors[::-1],[[1,0]]))

    def test_baseline_uses_the_same_mean_aggregation_as_runtime(self):
        rows=[row('a1','A'),row('a2','A'),row('b1','B'),row('q','B','test')]
        metrics,predictions,_=retrieve(rows,[[1,0],[-1,0],[.8,.6],[1,0]])
        self.assertEqual(predictions[0]['predicted'],'B')
        self.assertEqual(predictions[0]['aggregation'],'mean_cosine')
        self.assertAlmostEqual(predictions[0]['score'],.8,places=6)
        self.assertEqual(metrics['evaluation_type'],'independent_test')

    def test_both_top1_and_margin_must_pass_and_scores_are_not_probabilities(self):
        ranked=[{'score':.8},{'score':.5}]
        self.assertTrue(decide(ranked,.7,.2)['accepted'])
        self.assertFalse(decide(ranked,.9,.2)['accepted'])
        self.assertFalse(decide(ranked,.7,.4)['accepted'])
        self.assertFalse(decide([{'score':.99}],.7,.2)['accepted'])
        self.assertAlmostEqual(decide(ranked)['margin'],.3)
        for threshold,margin in [(1.1,None),(None,-.1),(None,float('nan'))]:
            with self.assertRaises(ValueError): decide(ranked,threshold,margin)

    def test_test_images_cannot_be_inserted_into_gallery(self):
        with self.assertRaisesRegex(ValueError,'train only'):
            rank_templates([row('q','A','test')],[[1,0]],[[1,0]])

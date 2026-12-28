import unittest
from dataclasses import replace
from toolroute.model import TOOLS, Event, Outcome, Request, execute, make_trace, plans_for, eligible, phase_at
from toolroute.policies import AdaptivePlanner, Objective, choose_best, expected_utility, make_policies
from toolroute.benchmark import run_seed, aggregate, bootstrap_interval

class ModelTests(unittest.TestCase):
    def test_reproducible_shared_trace(self):
        self.assertEqual(make_trace(4, 20, "abrupt"), make_trace(4, 20, "abrupt"))
        self.assertNotEqual(make_trace(4, 20, "abrupt"), make_trace(5, 20, "abrupt"))

    def test_phase_boundaries(self):
        self.assertEqual([phase_at("recurrent", i, 9) for i in range(9)], [0,0,0,1,1,1,0,0,0])
        self.assertEqual([phase_at("abrupt", i, 4) for i in range(4)], [0,0,1,1])

    def test_all_plans_respect_hard_constraints(self):
        for event in make_trace(42, 150, "recurrent"):
            r = event.request
            for plan in plans_for(r, 3):
                self.assertEqual(len(set(plan)), len(plan))
                self.assertTrue(all(eligible(r, TOOLS[i]) for i in plan))
                self.assertLessEqual(sum(TOOLS[i].cents for i in plan), r.budget)
                self.assertLessEqual(sum(TOOLS[i].worst_latency for i in plan), r.deadline)
                d = execute(event, plan, 3)
                self.assertFalse(d.violation)
                self.assertLessEqual(d.cost, r.budget)
                self.assertLessEqual(d.elapsed, r.deadline)

    def test_executor_fails_closed(self):
        r = Request(0,"retrieve",True,20,500)
        e = Event(r,0,tuple(Outcome(True,t.latency) for t in TOOLS))
        for bad in ((5,), (0,0), (1,2), (999,), (0,1,6,3)):
            self.assertTrue(execute(e,bad,3).violation)
            self.assertEqual(execute(e,bad,3).cost,0)

    def test_early_stop(self):
        r = Request(0,"retrieve",False,20,500)
        e = Event(r,0,tuple(Outcome(True,t.latency) for t in TOOLS))
        d = execute(e,(0,1,6),3)
        self.assertEqual(d.attempted,((0,True),))
        self.assertEqual(d.cost,TOOLS[0].cents)

    def test_infeasible_abstention(self):
        r = Request(0,"transform",True,1,10)
        self.assertEqual(plans_for(r,3),((),))

class PolicyTests(unittest.TestCase):
    def test_expected_utility_analytic(self):
        r = Request(0,"retrieve",False,10,200)
        p = (.5,.4,0,0,0,0,0)
        obj = Objective(.2,.3,2)
        expected=.7 - .2*(2+.5*3)/10 - .3*(65+.5*80)/200
        self.assertAlmostEqual(expected_utility((0,1),p,r,obj),expected)

    def test_optimizes_all_feasible_plans(self):
        r=Request(0,"retrieve",False,12,400)
        obj=Objective()
        probs=tuple(t.probability(r.kind,0) for t in TOOLS)
        chosen=choose_best(r,obj,probs)
        self.assertAlmostEqual(expected_utility(chosen,probs,r,obj),
                               max(expected_utility(p,probs,r,obj) for p in plans_for(r,3)))

    def test_learning_observed_attempts_and_decay(self):
        p=AdaptivePlanner(Objective(),decay=.95,optimism=0)
        r=Request(0,"retrieve",False,12,400)
        e=Event(r,0,tuple(Outcome(False,t.latency) for t in TOOLS))
        before=p.estimate(r,0)
        p.observe(r,execute(e,(0,),3))
        self.assertLess(p.estimate(r,0),before)
        self.assertEqual(p.get_evidence("retrieve",1,0),(0,0))
        self.assertGreater(p.estimate(replace(r,index=60),0),p.estimate(r,0))

    def test_every_policy_feasible(self):
        for name, policy in make_policies(Objective(),3).items():
            for event in make_trace(3,40,"abrupt"):
                plan=policy.choose(event.request,event.phase if name=="oracle" else 0)
                self.assertIn(plan,plans_for(event.request,3))
                policy.observe(event.request,execute(event,plan,3))

    def test_seed_summary_and_paired_bootstrap(self):
        rows=run_seed(2,36,"abrupt",Objective())+run_seed(3,36,"abrupt",Objective())
        self.assertEqual(rows,run_seed(2,36,"abrupt",Objective())+run_seed(3,36,"abrupt",Objective()))
        report=aggregate(rows)
        self.assertTrue(all(x["violations"]==0 for x in report))
        self.assertEqual(bootstrap_interval([.1,.1,.1]),[.1,.1])
        for row in report:
            self.assertGreaterEqual(row["success"],0)
            self.assertLessEqual(row["success"],1)

if __name__=="__main__":
    unittest.main()

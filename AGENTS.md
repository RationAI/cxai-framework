# Demo changes

Before handing off a change to the observer, reader, evidence views or demo page, run
`scripts/check_demo.sh` and inspect the desktop and phone screenshots under
`build/observer-check/`. Rebuild the page first if its sources or recordings changed.
Check the words in the summary, the raw observer reply, the actual image sent to the
observer, and the score comparison. Report any mismatch or check that could not run.
When prompts or rendering change, run the local vision model on the affected cases.
Keep the expected objects in the test fixtures, outside the agent.

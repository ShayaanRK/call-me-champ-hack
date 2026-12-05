# Guardian: the pitch

Team Token Mafia. This file is everything one of us needs to give the pitch alone: the script, a worked example,
the comparison with products you can buy today, the demo plan, and answers to the questions we expect.

Numbers marked **[bench]** come from `bench/RESULTS.md` once Shayaan has run the benchmark. Never say a number out
loud that is not in that file or in the README's "Observed or expected" table.

---

## 1. The three-minute script

**0:00 – Problem (30 s)**
> More than 55 million people live with dementia (WHO), and many of them live at home, looked after by family.
> The family's fears are usually the same few things: Mom forgets her pills or takes them twice, she leaves
> the stove on, she falls and can't get up, she walks out of the house at three in the morning, and she keeps
> losing her glasses and keys.

**0:30 – What people buy today (30 s)**
> Today a family buys a separate gadget for each fear: a fall pendant, a stove shut-off, a pill dispenser,
> Bluetooth tags. That is four devices, monthly fees, and Mom has to remember to wear, charge or use each one.
> The pendant is in the bathroom drawer at 3 AM.

**1:00 – Guardian (40 s)**
> Guardian uses ordinary cameras she never has to touch. One computer at home runs person and pose detection and
> five simple rules: pills, stove, falls, night exits and lost objects. When something is wrong, the son gets a
> Telegram message with a photo of what the camera saw. The video stream stays in the house.
> Where pixels are not enough, like reading which pill compartment is empty, a cloud AI double-checks a single
> picture, and Guardian still works if that AI is switched off.

**1:40 – Live demo (60 s)**: see section 4. If anything fails, switch to the backup video at once.

**2:40 – Honesty and next steps (20 s)**
> What we have measured: **[bench: fps and memory on our laptop, accuracy on N clips]**. What we have not:
> real homes and real patients. Next we want to replace the cloud AI with a model that runs on the same computer,
> and test with a family who agrees to it.

---

## 2. One night, step by step: Mom at the door at 02:55

Setup: the real-home `config.yaml`, with a camera called **Front door** watching the hallway. Night hours are
22:00–06:00. Times come from the code's default settings; network and AI delays have **not** been measured.

| Time | What happens in the house | What Guardian does | What the son sees |
|------|---------------------------|--------------------|-------------------|
| 02:54:58 | Mom walks into the hallway and stands at the front door | The pose model finds a person whose box overlaps the door zone. It is night, so the rule starts counting. | Nothing yet |
| 02:55:01 | She is still at the door (3 s, `dwell_seconds`) | Saves a photo with the door marked in red, logs a critical alert, shows a red banner on the dashboard (with a beep if sound is enabled), and queues the Telegram message | |
| a few seconds later (not measured) | | Telegram delivers the message | 🚨 **Mom is at the front door at night** (Front door). *Seen at the door at 02:55. They may be about to leave the house. Please call them now.* With the photo. His phone rings only if Telegram is allowed through Do Not Disturb. |
| shortly after (AI delay not measured) | | If AI checks are on, the door photo goes to Claude, which answers whether she is wearing outdoor clothes or reaching for the handle | 🚨 **Mom looks ready to go outside**: *"She is wearing a coat and holding the door handle."* (or a calm "Door check" note if not) |
| 02:55–02:58 | **Case A:** she turns around and goes back to the bedroom | Cameras keep seeing her, so no further alarm | He can call her, or send `/snap` to see the hallway now |
| 02:58 | **Case B:** she opens the door and goes out | No camera has seen anyone for 3 min (`left_home_minutes`) since the door alert | 🚨 **Mom may have LEFT THE HOUSE**. *Seen at the door at 02:55, and nobody has been seen on any camera for 3 min. Check on them or call for help.* |

What to say about the weak spots of this example:
- If she goes into a room without a camera, such as the bathroom, for more than 3 minutes, Case B fires even
  though she is home. That is a false alarm we accept: a phone call settles it.
- Guardian cannot tell her apart from a carer who leaves at night. A night carer means changing the night hours.
- Without internet the alert appears only on the computer at home, which helps nobody at 3 AM. The internet link
  is the single point of failure (Hamid is adding retries and a local alarm).

---

## 3. Why not just buy something?

Prices are rough European retail ranges from memory, **not checked**. Verify them before the pitch, or say
"roughly" and do not quote exact figures.

| Option | Covers | Rough cost | Effort for the family | What it misses |
|--------|--------|------------|-----------------------|----------------|
| Fall pendant or watch with automatic fall detection | Falls (and an SOS button) | €50–250 device, often €20–40 a month for a call centre | She must wear and charge it every day | Not worn at night or in the shower; does nothing for pills, stove, wandering or lost objects; may miss slow, sliding falls |
| Stove shut-off device | Stove | €200–600, plus an electrician | One-time installation | Only the stove; models differ for gas and electric; usually no photo for the family |
| Automatic pill dispenser | Pills | €100–700 to buy, or a monthly subscription | Someone refills it every week | Knows the pills were dispensed, not that she took them; only pills |
| Bluetooth item trackers | Lost objects | €25–35 per tag | Attach a tag to each item and replace batteries | Hard to attach to glasses or hearing aids; she has to use a phone app to search |
| **Guardian** | Falls, stove, pills, night exits, lost objects | A home computer (existing laptop, or roughly €150–400 for a mini PC), €30–60 per camera, Claude usage **[bench]** | Mount cameras, draw zones once per camera, set up Telegram | Anything outside camera view; small objects; cannot tell people apart; needs internet to reach the phone; cameras in the home are a real privacy cost |

The honest pitch is **not** "Guardian is better than each of these". It is: one setup she never has to touch,
covering five risks at once, with a photo so the family can judge the situation before they panic.
A family that only worries about falls is better served by a pendant.

---

## 4. The demo

Use `config.demo.yaml` with the laptop webcam. Do the run in this order, the safest first:

1. **Pills** (most reliable to stage). Take today's pills, then another compartment, and show "double dose" or "wrong day".
2. **Night exit**. Restart with `--fake-time 02:55`, walk into the left third of the picture, and show the phone.
3. **Fall**. Only if there is room to lie down 3 m from the camera.
4. **Stove**. Orange object in the bottom-right zone. Use it only after Hamid's `ai_confirm: false` fix for the demo,
   otherwise the AI may correctly say "that is not a stove" and hold the alarm back.
5. **Lost glasses**. `/where glasses` on Telegram.

Have Telegram open on a phone that can be shown to the jury (screen mirroring, or hold it up to the laptop camera).

### Backup video

Record it after Hamid merges fixes 1–3, on the final demo laptop, following the order above, with the dashboard and
the phone visible together. Keep it under 90 seconds, with a caption on each scene ("02:55, fake clock"). Save one copy
on the laptop and one on a USB stick, and test that it plays with Wi-Fi off.

Shot list:
- [ ] Dashboard with the five rules running
- [ ] Pills: dose taken ✅, then double dose 🚨, then the phone
- [ ] Night exit: walk to the door, alert on the dashboard, then on the phone, then "may have LEFT THE HOUSE"
- [ ] Fall: lie down, alert, then stand up and "is up again"
- [ ] Stove: orange object, then "Stove left on"
- [ ] `/where glasses`: the reply with a photo

---

## 5. Questions we expect, and our answers

**"This is a Local AI hackathon. Why do you call Claude in the cloud?"**
The detection and all five alarm rules run on the home computer, and Guardian works with the cloud AI turned off
(`vlm.enabled: false`). The cloud AI is a second opinion for a few hard cases: which pill compartment is empty,
"is the stove really on", "is she dressed to go out", and the live object search. Replacing it with a small vision
model on the same computer is our first next step. Do not claim it is fully local today.

**"What leaves the house?"**
Alert photos and `/snap` pictures go through Telegram to the family. With AI checks on, single frames go to Claude
when a rule fires, and the dashboard search sends one frame from every camera. The video itself never leaves.
The README section "Where data goes" lists every case.

**"Does it work without internet?"**
The rules keep running and alerts show on the computer's screen, but they cannot reach the son's phone. That is the
biggest weakness. Hamid is adding retries and a local alarm sound.

**"How accurate is it?"**
Only quote **[bench]**: hits, misses and false alarms on our N test clips. Then say what the clips were (our team,
our room) and that real homes will be worse. Never quote a percentage that is not in `bench/RESULTS.md`.

**"How many false alarms will the family get?"**
Not measured in a real home. Each rule waits before alarming (3 s at the door, several seconds on the floor,
minutes for the stove) and alerts have cooldowns, to avoid alarm fatigue.

**"Can it tell Mom from a visitor?"**
No. Any person counts. Visitors mostly matter for the night rule and the stove rule; the night hours and the
kitchen zone can be adjusted.

**"What hardware does a family need, and what does it cost?"**
A computer that stays on and one camera per room that matters. Performance on our laptop: **[bench]**. Cloud AI cost: **[bench]**, or "not measured".

**"Isn't putting cameras on someone with dementia a violation of their privacy?"**
It is a real cost, and the person should agree while they still can, or their legal representative and doctor if
they can't. We recommend no bedroom camera, or one that sees only the floor next to the bed, and keeping every
frame at home except the alert photo. See the README section "Consent and bedroom cameras".

**"Why not a fall pendant?"**
For falls alone, a pendant is a good choice. But it only works if worn, and it covers one risk. Guardian is for
families worried about several risks at once, and needs nothing from the patient.

**"What did you build, and what did you reuse?"**
We reused the YOLO models (Ultralytics) and Claude. We built the five rules, the pill box comparison, the rotated
frame check for people lying down, the alert system, the dashboard and the Telegram bot, plus tests that run every
rule on synthetic frames.

**"What would you do next?"**
1. A local vision model instead of the cloud AI.
2. Test in one real home, with consent, for a week, and count false alarms.
3. Recognise the patient versus a carer.

---

## 6. Before you go on stage

- [ ] `git pull` on the demo laptop; the code is frozen
- [ ] Models already downloaded (run once while online)
- [ ] Telegram bot token and chat id set; a test alert reaches the phone
- [ ] Phone set to let Telegram through Do Not Disturb, volume up
- [ ] Dashboard open, **Enable sound** clicked
- [ ] Backup video on the laptop and on a USB stick
- [ ] Rehearsed twice, once with Wi-Fi off
- [ ] All [bench] placeholders above replaced with Shayaan's numbers

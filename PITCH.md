# Guardian: the pitch

Team Token Mafia. This file is everything one of us needs to give the pitch alone: the script, a worked example,
the comparison with products you can buy today, the demo plan, and answers to the questions we expect.

Guardian does two things: **pills** and **lost objects**, and by default **everything runs on the home computer**.
Only say a number out loud if it is in `bench/results/` or in the README's "Observed or expected" table.
Places marked **[eval]** are waiting for `bench/evaluate.py` to be run on real pictures of our pill box and items.

---

## 1. The three-minute script

**0:00 – Problem (30 s)**
> More than 55 million people live with dementia (WHO), and many of them live at home, looked after by family.
> Two worries come up every day. Did Mom take her pills, or did she take them twice because she forgot she already
> had? And where are her glasses, her keys, her hearing aid, again?

**0:30 – What people buy today (30 s)**
> Families buy a pill dispenser for the first problem and Bluetooth tags for the second. The dispenser has to be
> refilled every week and only knows that a dose came out. The tags have to be clipped onto each thing, and you
> can't clip one to a pair of glasses or a hearing aid.

**1:00 – Guardian (40 s)**
> Guardian uses a camera above the pill box she already has, and cameras that see where things get put down.
> A computer at home looks into each compartment before and after she uses the box, and keeps a "last seen" photo
> of each item. If she empties a second compartment two hours after the first, her son gets "possible double dose"
> with a photo. When she can't find her glasses, he types `/where glasses` and gets the photo of where they were.
> All of this runs on that one computer: no cloud AI, and it keeps working without internet. When the camera can't
> tell what happened, Guardian says "please check the pill box" instead of guessing.

**1:40 – Live demo (60 s)**: see section 4. If anything fails, switch to the backup video at once.

**2:40 – Honesty and next steps (20 s)**
> On an ordinary laptop processor, with three cameras, Guardian uses less than one processor core and about
> 600 MB of memory. We cut that from more than two cores and 1.7 GB by running the detector only when something
> moves. **[eval: how often it reads the pill box right, and finds the glasses, on our real test pictures]**.
> We have not tested it in a real home yet. Next: a week with one family, with their consent.

---

## 2. One morning, step by step: the double dose

Setup: the real-home `config.yaml`, with the **Kitchen** camera above a 2×7 pill organizer (AM and PM rows) and
doses at 08:00 and 20:00. A second dose within 4 hours counts as a double dose. The cloud AI is off (the default).
Telegram's delivery time has **not** been measured.

| Time | What happens in the kitchen | What Guardian does | What her son Marco sees |
|------|-----------------------------|--------------------|-------------------------|
| 08:05 | Mom opens **Tue AM** and takes her pills | Sees motion in the pill box zone and waits until it has stopped for 3 s. Then, for each compartment, it checks whether it changed and whether it now has fewer outlines and shadows (fewer pills). Only Tue AM changed, and it looks emptier. | |
| 08:05, a moment later | | Saves the dose and a photo | ✅ **Mom's pills: Tue AM removed**. *Pills removed from Tue AM. At 08:05.* With the photo. |
| 10:20 | She doesn't remember taking them and opens **Wed AM** | Same steps: Wed AM looks emptier | |
| 10:20, a moment later | | That is 2.3 h after the 08:05 dose, under the 4 h limit. Raises a critical alert and beeps on the home computer. | 🚨 **Possible DOUBLE DOSE: Mom**. *Pills taken at 10:20 from Wed AM, only 2.3 h after the previous dose (Tue AM at 08:05).* With the photo. |
| 10:21 | | | Marco calls Mom, or her GP or pharmacist, to ask what to do about the extra dose |

When it is less certain:
- **The camera can't read it clearly** (a compartment changed but doesn't look clearly emptier, or a hand or the light
  changed most of the box): no "pills removed" message. Marco gets **"Please check Mom's pill box"**. This avoids the
  worst mistake: reminding her to take pills she has already taken.
- **A refill:** compartments that look fuller are reported as "pills were added", not as a dose.
- **Nothing taken by 09:00:** **"No pills seen taken"**. If the camera was down for part of that hour, Marco gets
  **"Could not check Mom's 08:00 pills"** instead, so a broken camera is not mistaken for a missed dose.
- **No internet:** the pill box is still read and the beep still sounds at home. Phone alerts are kept and retried,
  marked "DELAYED". They are lost if Guardian is closed first.
- **Weak spots to admit:** it cannot see whether she swallowed the pills. If she tips them into her hand and puts
  them back, the result depends on how the compartment looks afterwards. The thresholds have not been tuned on a
  real pill box yet.

### The second story, if there is time: the glasses

Mom puts her glasses on the coffee table at 14:10. The living room camera notices the movement, runs the object
detector, and after two sightings in a row stores "glasses, last seen 14:10, coffee table" with a photo. At 16:30 she
can't find them. Marco sends `/where glasses` and gets *"glasses last seen 2 h ago in the Living room, coffee table
(detector score 0.xx; check the photo)"*, with the photo, and tells her where to look.

---

## 3. Why not just buy something?

Prices are rough European retail ranges from memory, **not checked**. Verify them before the pitch, or say
"roughly" and do not quote exact figures.

| Option | Rough cost | Effort for the family | What it does well | What it misses |
|--------|------------|-----------------------|-------------------|----------------|
| Automatic pill dispenser | €100–700 to buy, or a monthly subscription | Someone refills it every week, with the pills sorted the way the machine needs | Locks away the other doses, so a double dose is physically hard; reminds her with sound and light | Knows a dose came out, not that she took it; needs a power socket and a carer to refill; only pills |
| Bluetooth item trackers | €25–35 per tag | Clip a tag to each item and change batteries | Rings the item, finds it in another room or outside the house | Too big for glasses or hearing aids; she or a carer has to use a phone app to search; one tag per item |
| **Guardian** | A home computer (an existing laptop, or roughly €150–400 for a mini PC) and €30–60 per camera; no subscription and no AI fees by default | Mount cameras, draw the pill box and places once, set up Telegram | Works with the pill box and things she already has; a photo of what happened; covers glasses and hearing aids; runs offline | Cannot lock pills away; only sees what is in camera view; small items are hard to see from far away; cameras at home are a real privacy cost |

The honest line: a dispenser **prevents** a double dose, Guardian **notices** it and tells the family, with a photo.
For a person who still uses her own pill box, Guardian needs no change in habits. Together, a dispenser and Guardian
would be stronger than either alone.

---

## 4. The demo

Use `config.demo.yaml` with the laptop webcam: a 7-day pill box in the bottom-middle zone, every compartment full,
and a desk area for items. Before going on stage, **delete the `data_demo` folder** so rehearsal doses do not count.

1. Start with `--fake-time 07:55` so the clock is just before the 08:00 dose.
2. **Pills removed:** take all the pills out of today's compartment. Show "Mom's pills: … removed" on the dashboard
   and the phone.
3. **Double dose:** empty the next compartment. Show the red alert, the beep and the phone.
4. **Lost glasses:** put glasses on the desk, wait a few seconds, take them away, then search "glasses" on the
   dashboard or send `/where glasses`. Show the photo.
5. **Optional, strong for a Local AI jury:** do it with Wi-Fi off. Everything except the phone works, and the phone
   gets the alerts, marked "DELAYED", once Wi-Fi is back.

Have Telegram open on a phone that can be shown to the jury (screen mirroring, or hold it up to the camera).

### Backup video

Record it on the final code, on the demo laptop, following the steps above, with the dashboard and the phone visible
together. Keep it under 90 seconds, with a caption on each scene ("clock set to 07:55"). Save one copy on the laptop
and one on a USB stick, and check that it plays with Wi-Fi off.

Shot list:
- [ ] Dashboard: pill box zone with the compartment names, and the "pills today" panel
- [ ] Today's compartment emptied, then "pills removed" ✅ on the phone
- [ ] Next compartment emptied, then 🚨 double dose, the beep, the phone
- [ ] Glasses on the desk, then removed, then `/where glasses` with the photo
- [ ] Wi-Fi off: an alert on the dashboard, then the "DELAYED" message arriving when Wi-Fi is back

---

## 5. Questions we expect, and our answers

**"Is it really local?"**
Yes, by default. The pill box is read with plain image processing on the computer, and the object detector
(YOLO-World) runs there too. It needs the internet once, to download the models; after that it starts and runs
offline. Only the phone alerts need the internet. There is an optional Claude check for families who want a second
opinion, but it is off unless you switch it on.

**"What leaves the house?"**
With the defaults, only the alert messages and photos sent to the family's phone through Telegram (or text through
ntfy). If someone switches the Claude check on, the pill box pictures and live-search pictures go to Claude too. The
README lists every case.

**"How accurate is it?"**
**[eval]**. If those numbers are not ready: "We have measured speed, not accuracy yet. The pill reading has not been
tested on a real pill box." Never quote a percentage that is not in `bench/results/`.

**"What hardware does it need?"**
On an 11th-generation Intel laptop processor (i7-1165G7), no graphics card, three cameras: under one processor core busy and about
600 MB of memory. The object detector takes about 130 ms per picture at full size, or 47 ms at the smallest size,
but we have not yet measured what the smaller size misses.

**"What if she takes the pills out and puts them back?"**
It depends on how the compartment looks afterwards. If it looks the same, nothing is recorded. If it looks different
but not clearly emptier, the family gets "please check the pill box". We have not measured this case.

**"Why not just use a pill dispenser?"**
A dispenser is better at preventing a double dose, because it locks the other doses away. But someone has to refill
it every week and it only covers pills. Guardian works with the box she already has, and also finds her glasses.

**"Why not Bluetooth tags?"**
They are great for keys and wallets. You can't put one on glasses or a hearing aid, and she has to use an app to
search. Guardian needs nothing attached to anything.

**"Does it work without internet?"**
Yes, apart from reaching the phone. The pill box, the object log, the dashboard and the beep keep working. Phone
alerts are retried when the connection comes back, marked "DELAYED".

**"Isn't a camera on someone with dementia a violation of their privacy?"**
It is a real cost. The person should agree while they can, or their legal representative and doctor if they can't.
The cameras only need to see the pill box and the places where things get put down. Our example setup has no
bedroom camera, and with the defaults no picture goes to any AI company.

**"What did you build, and what did you reuse?"**
We reused YOLO-World (Ultralytics) for the objects. We built the pill box reading, the dose rules (removed, added,
missed, double, wrong day, unclear, could not check), the motion gate that cut the processor load, the "last seen"
log, alert retries, the camera watchdog, the dashboard, the Telegram bot, the tests, and tools to capture and score
real examples.

**"What would you do next?"**
1. Tune and score the pill reading on many real pill boxes and lighting conditions.
2. A week in one real home, with consent, counting false alarms.
3. A reminder that speaks to her at the pill box, not only to her son.

---

## 6. Before you go on stage

- [ ] `git pull` on the demo laptop; the code is frozen
- [ ] Started once while online, so the models are downloaded and the detector copy is saved in `weights/`
- [ ] `data_demo` folder deleted
- [ ] Telegram bot token and chat id set; a test alert reaches the phone
- [ ] Phone volume up, Telegram allowed through Do Not Disturb
- [ ] Backup video on the laptop and on a USB stick
- [ ] Rehearsed twice, once with Wi-Fi off
- [ ] Every [eval] placeholder replaced with real numbers, or changed to "not measured"

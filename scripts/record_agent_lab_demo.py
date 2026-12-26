"""Record the README walkthrough and stills of the Agent Lab from the running windows.

Every frame is a grab of the real Qt windows driven through their own buttons;
only the caption strip under each frame is added afterwards. The stills in
docs/media/agent-lab*.png are grabs of the same windows without captions.
Deterministic for the seeds below, apart from the session dates the review
window prints and the quick test's wording if timing changes.

    QT_QPA_PLATFORM=offscreen python scripts/record_agent_lab_demo.py
"""
import hashlib
import io
import json
import os
import platform
import sys
import tempfile
from pathlib import Path

os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
# Sessions and saved strategies go to a throwaway folder, never the user's data folder.
os.environ['POKERLAB_DATA_DIR']=tempfile.mkdtemp(prefix='pokerlab-demo-')
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from PIL import Image,ImageDraw,ImageFont
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QBuffer,QIODevice

OUT=ROOT/'docs/media'
WIDTH=1140
FRAME_MS=250
FONT=str(ROOT/'desktop/assets/DejaVuSans.ttf')
SEEDS={'table':102,'showdown':105,'sit_and_go':601,'review':31}


def grab(widget):
    buffer=QBuffer();buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    widget.grab().save(buffer,'PNG')
    return Image.open(io.BytesIO(bytes(buffer.data()))).convert('RGB')


def main():
    from desktop.editor import StrategyEditor
    from desktop.lab import LabWindow,OpponentsDialog,prepare
    from desktop.labmodel import RANDOM
    from desktop.review import ReviewWindow
    app=QApplication.instance() or QApplication([]);prepare(app)
    window=LabWindow(seed=SEEDS['table']);window.show();app.processEvents()
    frames=[]
    stills=[]

    def settle(*widgets):
        for w in widgets:
            if isinstance(w,LabWindow):w.finish_matrix_now()
        for _ in range(4):app.processEvents()

    def hold(title,detail,seconds,widget=None,source=None,still=None):
        settle(source or window,widget)
        shot=grab(source or window)
        if still:
            path=OUT/f'{still}.png'
            grab(widget if widget is not None else source or window).save(path,optimize=True)
            stills.append(path)
        if widget is not None:
            top=grab(widget)
            shot=Image.blend(shot,Image.new('RGB',shot.size,'#0b1319'),.55)
            shot.paste(top,((shot.width-top.width)//2,(shot.height-top.height)//2))
        height=round(shot.height*WIDTH/shot.width)
        frame=Image.new('RGB',(WIDTH,height+62),'#0b1319')
        frame.paste(shot.resize((WIDTH,height),Image.Resampling.LANCZOS),(0,0))
        draw=ImageDraw.Draw(frame)
        draw.text((24,height+10),title,fill='#efce8b',font=ImageFont.truetype(FONT,17))
        draw.text((24,height+34),detail,fill='#8ea6b1',font=ImageFont.truetype(FONT,13))
        frames.extend([frame]*max(1,round(seconds*1000/FRAME_MS)))

    def play_until(test,limit=400,window=window):
        for _ in range(limit):
            view=window.view
            if test(view):return True
            if window.table.over:break
            if view['done']:window.next_hand()
            elif view['pending']:window.follow.click()
        raise RuntimeError('Scene not reached')

    def opponent_bet(view):
        o=view['observation']
        live={r[0] for r in o['history'] if r[2]!='fold'}-{o['seat']}
        folded={r[0] for r in o['history'] if r[2]=='fold'}
        return [s for s in live-folded if any(r[0]==s and r[2] in ('raise','allin') for r in o['history'])]

    hold('Sit down at a table.','Named opponents, a moving button and stacks that carry over. Your policy coaches and you decide.',
         2.0,still='agent-lab')
    hold('See what every action is worth.','T10 learned these values from millions of simulated hands. '
         'The grid is T10 asked about all 169 hands, and the pinned policies answer the same spot.',2.25)
    window.follow.click()
    play_until(lambda v:v['pending'] and len(v['board'])>=3 and opponent_bet(v))
    hold('On every street, for every size.','Equity against their likely ranges and against random hands, next to the '
         'price, and what folding, calling and each raise size win on average.',2.5)
    seat=opponent_bet(window.view)[0]
    player=window.view['order'].index(seat)
    window.seat_clicked(player)
    hold('Click a player to read their range.','The hands their betting points to, from a model fitted to simulated play. '
         'Under each player: VPIP/PFR, aggression, hands seen.',3.0,still='agent-lab-range')
    window.seat_clicked(player)
    # A second table whose opening hand reaches a showdown when the coach is followed.
    second=LabWindow(seed=SEEDS['showdown']);second.show();app.processEvents()
    play_until(lambda v:v['done'] and v['shown'] and v['active'][v['hero']],limit=40,window=second)
    hold('Showdowns reveal what they held.','Net result, session line and how often you agreed with the coach '
         'update after each hand.',2.0,source=second)
    second.close()
    dialog=OpponentsDialog(window,[RANDOM,'T04',RANDOM,'S18',RANDOM],False,True)
    dialog.setStyleSheet(app.styleSheet());dialog.show()
    hold('Choose who you play against.','Any of the 98 policies or your own per seat, or Random. '
         'Hide their policies and read them from their play.',2.5,dialog,still='agent-lab-opponents')
    window.set_opponents(dialog.spec(),reveal=False,carry=True);dialog.close()
    window.players.setCurrentIndex(window.players.findData(5))
    play_until(lambda v:v['pending'])
    hold('Two to six players.','Five sit at this table. The coach learned at every size, and the reads and '
         'ranges follow the players you face.',2.0)
    window.follow.click()
    play_until(lambda v:v['pending'] and not v['board'] and v['observation']['street_raises']>=1)
    window.set_mode('quiz')
    hold('Quiz mode hides the answer.','Policies show as ??? at this table. Act first; the coach, '
         'the comparison and the range stay hidden until you do.',2.0)
    window.call.click() if window.view['pending'] else None
    hold('Then it grades the decision.','Same action, a different size or a different action, with the big blinds it gives up.',2.0)
    window.set_mode('watch')
    for _ in range(70):window.watch_step()
    hold('Or watch a policy play your seat.','Hands run by themselves and the session line fills in.',2.0)
    window.set_mode('coach')

    sng=LabWindow(seed=SEEDS['sit_and_go']);sng.show();app.processEvents()
    sng.format.setCurrentIndex(sng.format.findData('sng'))
    play_until(lambda v:v['pending'] and sng.advice['facts'].get('icm') is not None,limit=3000,window=sng)
    hold('Sit and go: blinds rise, players bust, prizes count.','Each stack shows its share of the prize pool. '
         'Facing an all-in, the blue mark is the equity a call needs in prize money.',3.0,source=sng,still='agent-lab-sng')
    sng.close()

    # A session with some decisions played differently on purpose, for the review window.
    practice=LabWindow(seed=SEEDS['review']);practice.show();app.processEvents()
    decisions=0
    for _ in range(600):
        view=practice.view
        if practice.table.session()['hands']>=30:break
        if view['done']:
            practice.next_hand();continue
        advice,o=practice.advice,view['observation']
        decisions+=1
        if decisions%3==0 and o['to_call'] and advice['action']=='fold':practice.play('call')
        elif decisions%3==0 and o['to_call'] and advice['action'] in ('call','raise'):practice.play('fold')
        else:practice.follow.click()
    review=ReviewWindow(practice.store,current=practice.session,coach='T10')
    review.setStyleSheet(app.styleSheet());review.show()
    hold('Review the session afterwards.','Agreement by position and street, your tendencies, and the spots you '
         'played differently, most value lost first, each one replayable.',3.0,review,still='agent-lab-review')
    review.close();practice.close()

    editor=StrategyEditor(window,'T07',['S08','S18','S23','S33','S53'],6)
    editor.setStyleSheet(app.styleSheet());editor.show();editor.update_preview()
    editor.quick_test(deals=200);editor.worker.wait()
    for _ in range(10):app.processEvents()
    hold('Edit a strategy, test it, tune it.','T07 is S55 after the automatic tuner, with range equity on. '
         'The grid redraws as sliders move; a quick test plays it on paired deals.',3.0,editor,still='agent-lab-editor')
    editor.close()

    window.players.setCurrentIndex(window.players.findData(2))
    window.depth.setCurrentIndex(window.depth.findData(12))
    window.strategy.setCurrentIndex(window.strategy.findData('T01'))
    window.four.setChecked(True)
    play_until(lambda v:v['pending'] and window.advice['policy_details'].get('policy_path')=='nash_jam')
    hold('Heads-up, 12 big blinds: the Nash jam range.','T01 was solved in this repository; split cells are mixed actions.',
         2.5,still='agent-lab-shortstack')
    window.close();app.processEvents()

    for index,image in enumerate(frames):
        frames[index]=image=image.copy()
        draw=ImageDraw.Draw(image)
        draw.line((24,image.height-4,image.width-24,image.height-4),fill='#1c2d38',width=3)
        draw.line((24,image.height-4,24+(image.width-48)*(index+1)/len(frames),image.height-4),fill='#7fd1b5',width=3)
    encoded=[]
    for image in frames:
        # Keep the exact suit and card-face colours through palette reduction.
        palette=image.quantize(colors=250,method=Image.Quantize.MEDIANCUT)
        colors=palette.getpalette();colors.extend([0]*(768-len(colors)))
        colors[750:768]=[210,31,43, 251,251,248, 23,35,42, 31,111,210, 29,138,74, 239,206,139]
        palette.putpalette(colors)
        encoded.append(image.quantize(palette=palette,dither=Image.Dither.NONE))
    path=OUT/'agent-lab.gif'
    encoded[0].save(path,save_all=True,append_images=encoded[1:],duration=FRAME_MS,loop=0,optimize=True,disposal=1)
    entries=[{'path':str(path.relative_to(ROOT)),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
              'bytes':path.stat().st_size,'duration_ms':len(encoded)*FRAME_MS,'size':list(encoded[0].size),
              'recorded_by':'scripts/record_agent_lab_demo.py','platform':platform.platform(),'seeds':SEEDS}]
    for still in stills:
        with Image.open(still) as image:
            size=list(image.size)
        entries.append({'path':str(still.relative_to(ROOT)),'sha256':hashlib.sha256(still.read_bytes()).hexdigest(),
                        'bytes':still.stat().st_size,'size':size,'recorded_by':'scripts/record_agent_lab_demo.py'})
    manifest_path=OUT/'manifest.json';manifest=json.loads(manifest_path.read_text())
    paths={e['path'] for e in entries}
    manifest['outputs']=[o for o in manifest['outputs'] if o['path'] not in paths]+entries[:1]
    manifest['stills']=[o for o in manifest.get('stills',[]) if o['path'] not in paths]+entries[1:]
    manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
    print(path.name,entries[0]['bytes'],entries[0]['duration_ms'],entries[0]['size'],len(stills),'stills')


if __name__=='__main__':main()

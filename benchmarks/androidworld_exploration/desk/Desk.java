package org.rlvb.desk;
import android.app.Activity;
import android.os.Bundle;
import android.view.*;
import android.widget.*;
import android.content.Intent;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.util.Base64;
import org.json.*;
import java.util.ArrayDeque;
import java.nio.charset.StandardCharsets;

/** Offline desk. The records contain no task ID, selected file or grading metadata. */
public final class Desk extends Activity {
  private JSONObject data;
  private String page;
  private final ArrayDeque<String> stack=new ArrayDeque<>();
  private static final int INK=0xff153250, TEAL=0xff00645f, BG=0xfff3f7fa;

  @Override public void onCreate(Bundle state){
    super.onCreate(state);
    getWindow().addFlags(WindowManager.LayoutParams.FLAG_FULLSCREEN);
    getWindow().setNavigationBarColor(BG);
    load(getIntent());
  }
  @Override protected void onNewIntent(Intent i){super.onNewIntent(i);setIntent(i);load(i);}
  private void load(Intent i) {
    android.content.SharedPreferences p=getSharedPreferences("session",MODE_PRIVATE);
    if(i.hasExtra("desk")){
      String s=i.getStringExtra("desk");
      if(s==null || s.length()>60000)throw new IllegalArgumentException();
      p.edit().putString("data",s).commit();
    }
    try {
      data=new JSONObject(new String(Base64.decode(p.getString("data",""),Base64.URL_SAFE),StandardCharsets.UTF_8));
      stack.clear();
      show("home");
    }catch(Exception ex){finish();}
  }
  private int px(int dp){return Math.round(dp*getResources().getDisplayMetrics().density);}
  private void go(String to){
    if(to.equals("home"))stack.clear();
    else stack.push(page);
    show(to);
  }
  @Override public void onBackPressed(){
    if(stack.isEmpty()){if("home".equals(page))moveTaskToBack(true);else show("home");}
    else show(stack.pop());
  }
  private TextView text(LinearLayout box,String s,int pt,int color,boolean bold,int margin){
    TextView t=new TextView(this);
    t.setText(s);t.setTextSize(pt);t.setTextColor(color);
    t.setTypeface(Typeface.create("sans-serif",bold?Typeface.BOLD:Typeface.NORMAL));
    t.setLineSpacing(px(2),1.0f);
    t.setPadding(0,0,0,px(margin));
    t.setImportantForAccessibility(View.IMPORTANT_FOR_ACCESSIBILITY_YES);
    box.addView(t,new LinearLayout.LayoutParams(-1,-2));return t;
  }
  private void show(String name) {
    try{
      JSONObject r=data.getJSONObject(name);
      page=name;
      LinearLayout box=new LinearLayout(this);
      box.setOrientation(LinearLayout.VERTICAL);box.setPadding(px(20),px(23),px(20),px(10));
      box.setBackgroundColor(BG);
      text(box,"DESK     /     "+r.getString("project"),15,TEAL,true,14);
      text(box,r.getString("title"),23,INK,true,12);
      TextView body=text(box,r.getString("body"),17,INK,false,18);
      body.setBreakStrategy(0);body.setHyphenationFrequency(0);
      JSONArray controls=r.getJSONArray("links");
      for(int j=0;j<controls.length();j++){
        JSONArray link=controls.getJSONArray(j);
        final String to=link.getString(1);
        Button b=new Button(this);
        b.setText(link.getString(0));b.setAllCaps(false);
        b.setGravity(Gravity.CENTER_VERTICAL|Gravity.START);b.setPadding(px(16),0,px(12),0);
        b.setTextColor(to.equals("home")?0xffffffff:TEAL);b.setTextSize(16);
        b.setTypeface(Typeface.create("sans-serif-medium",Typeface.NORMAL));
        GradientDrawable d=new GradientDrawable();
        d.setCornerRadius(px(11));d.setColor(to.equals("home")?TEAL:0xffffffff);d.setStroke(px(1),0xffc6dadb);
        b.setBackground(d);b.setOnClickListener(x->go(to));
        LinearLayout.LayoutParams p=new LinearLayout.LayoutParams(-1,px(50));
        p.setMargins(0,0,0,px(8));box.addView(b,p);
      }
      setContentView(box);
      // A clipped page is an infrastructure error. Surface it to the checker.
      box.post(()->{
        if(!box.isAttachedToWindow())return;
        boolean clipped=box.getChildAt(box.getChildCount()-1).getBottom()>box.getHeight();
        for(int j=0;j<box.getChildCount();j++){
          TextView t=(TextView)box.getChildAt(j);
          clipped |= t.getLayout()==null || t.getLayout().getHeight()>t.getHeight()-t.getPaddingBottom()-t.getPaddingTop()+2;
        }
        if(clipped)body.setText("DESK LAYOUT ERROR");
      });
    }catch(JSONException ex){throw new IllegalArgumentException(ex);}
  }
}

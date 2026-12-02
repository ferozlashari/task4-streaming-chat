import "./globals.css";
export const metadata = { title: "Streaming Document Chat", description: "Chat UI with streaming answers and saved sessions" };
export default function RootLayout({ children }) {
  return (<html lang="en"><body>{children}</body></html>);
}

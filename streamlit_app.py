st.session_state.safe_bite_image,
                use_container_width=True
            )

        if st.session_state.safe_bite_pdf is not None:

            st.download_button(
                label="⬇️ Download Inspection Report (PDF)",
                data=st.session_state.safe_bite_pdf,
                file_name=(
                    f"SafeBite_Audit_{report['audit_id']}.pdf"
                ),
                mime="application/pdf",
                use_container_width=True
            )

    st.caption(
        "Reports are kept in the current Streamlit session. "
        "They are not permanently stored in a database."
    )


# ---------------- HISTORY PAGE ----------------

elif page == "History":

    st.subheader("🕘 Inspection History")

    history = st.session_state.safe_bite_history

    if not history:

        st.info("No inspection history available yet.")

    else:

        for item in reversed(history):

            with st.container(border=True):

                st.write(f"**Audit ID:** {item['audit_id']}")

                st.write(f"**Date:** {item['timestamp']}")

                st.write(f"**Result:** {item['verdict']}")

                st.write(
                    f"**Confidence:** {item['confidence']:.1f}%"
                )

    st.caption(
        "History is stored only during the current session."
    )


# ---------------- ABOUT PAGE ----------------

elif page == "About":

    st.subheader("About SafeBite")

    st.write(
        "SafeBite Food Safety Inspector is an AI-assisted "
        "application for visual food-image screening."
    )

    st.markdown("""
    **Features**

    - Camera capture and image upload
    - AI-assisted food image classification
    - Basic visual discoloration screening
    - Downloadable PDF inspection report
    - Inspection history
    """)

    st.warning(
        "This application is not a laboratory test or certified "
        "food-safety assessment. A photo cannot establish "
        "microbiological safety."
    )

    st.caption(
        "Developed by Rakesh Ghosh & Sayantan Chakraborty"
    )


# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "© SafeBite Food Safety Inspector | AI-assisted visual screening"
)
